import base64
import json
from typing import Dict, Any, List

import boto3
from botocore.config import Config

from config import (
    AWS_REGION,
    CLAUDE_MODEL_ID,
    GUARDRAIL_ID,
    GUARDRAIL_VERSION
)

from prompts import (
    NOVA_REFINEMENT_PROMPT,
    INITIAL_CAPTION_PROMPT,
    PROMPT_ANALYSIS,
    FINAL_CAPTION_PROMPT
)

from retry_utils import aws_retry


bedrock_runtime = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    config=Config(
        read_timeout=300,
        connect_timeout=30,
        retries={"max_attempts": 3}
    )
)


class GuardrailBlockedError(Exception):
    pass


class ClaudeError(Exception):
    pass


BLOCK_MESSAGE = (
    "This request cannot be completed because it is outside the allowed "
    "social media content generation use case or violates the safety policy."
)


def _extract_claude_text(response_body: Dict[str, Any]) -> str:
    text_parts: List[str] = []

    for block in response_body.get("content", []):
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))

    return "\n".join(text_parts).strip()


@aws_retry(max_attempts=3)
def apply_guardrail_text(text: str, source: str = "INPUT") -> str:
    """
    Applies Bedrock Guardrail to text.

    Important:
    Do not use outputScope.
    Your previous error happened because outputScope is not valid.
    """
    if not text:
        return text

    if not GUARDRAIL_ID or not GUARDRAIL_VERSION:
        return text

    response = bedrock_runtime.apply_guardrail(
        guardrailIdentifier=GUARDRAIL_ID,
        guardrailVersion=GUARDRAIL_VERSION,
        source=source,
        content=[
            {
                "text": {
                    "text": text
                }
            }
        ]
    )

    action = response.get("action")

    if action == "GUARDRAIL_INTERVENED":
        outputs = response.get("outputs", [])

        if outputs:
            output_text = outputs[0].get("text", "").strip()
            if output_text:
                return output_text

        raise GuardrailBlockedError(
            response.get("actionReason", BLOCK_MESSAGE)
        )

    return text


@aws_retry(max_attempts=3)
def call_claude_text(
    prompt: str,
    max_tokens: int = 1000,
    temperature: float = 0.5
) -> str:
    """
    Call Claude with text-only prompt.
    """
    if not CLAUDE_MODEL_ID:
        raise ClaudeError("CLAUDE_MODEL_ID is missing.")

    safe_prompt = apply_guardrail_text(prompt, source="INPUT")

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": safe_prompt
                    }
                ]
            }
        ]
    }

    response = bedrock_runtime.invoke_model(
        modelId=CLAUDE_MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    generated_text = _extract_claude_text(response_body)

    return apply_guardrail_text(generated_text, source="OUTPUT")


@aws_retry(max_attempts=3)
def call_claude_vision(
    image_bytes: bytes,
    media_type: str,
    prompt: str,
    max_tokens: int = 1000,
    temperature: float = 0.5
) -> str:
    """
    Call Claude with image + text.
    """
    if not CLAUDE_MODEL_ID:
        raise ClaudeError("CLAUDE_MODEL_ID is missing.")

    safe_prompt = apply_guardrail_text(prompt, source="INPUT")

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_base64
                        }
                    },
                    {
                        "type": "text",
                        "text": safe_prompt
                    }
                ]
            }
        ]
    }

    response = bedrock_runtime.invoke_model(
        modelId=CLAUDE_MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    generated_text = _extract_claude_text(response_body)

    return apply_guardrail_text(generated_text, source="OUTPUT")


def refine_prompt_for_image_editing(
    user_prompt: str,
    product_name: str,
    brand: str,
    style: str,
    position: str
) -> str:
    """
    Claude refines the user's raw prompt before sending to Qwen.
    """
    prompt = f"""
{NOVA_REFINEMENT_PROMPT}

Product name:
{product_name}

Brand:
{brand}

User selected position:
{position}

Requested style:
{style}

User scene prompt:
{user_prompt}

Create a detailed image-editing prompt for Qwen-Image-Edit.
Remember: preserve the uploaded product. Change only the background/environment.
"""

    return call_claude_text(
        prompt=prompt,
        max_tokens=700,
        temperature=0.4
    )


def generate_initial_caption(
    image_bytes: bytes,
    media_type: str,
    product_name: str,
    brand: str,
    user_prompt: str,
    refined_prompt: str
) -> str:
    """
    Claude creates initial caption from generated image.
    """
    prompt = f"""
{INITIAL_CAPTION_PROMPT}

Product name:
{product_name}

Brand:
{brand}

Original user prompt:
{user_prompt}

Refined visual prompt:
{refined_prompt}

Create the initial caption.
"""

    return call_claude_vision(
        image_bytes=image_bytes,
        media_type=media_type,
        prompt=prompt,
        max_tokens=700,
        temperature=0.6
    )


def analyze_similar_posts(
    initial_caption: str,
    similar_posts: List[Dict[str, Any]]
) -> str:
    """
    Claude analyzes retrieved historical posts.
    """
    similar_posts_text = json.dumps(
        similar_posts,
        indent=2,
        ensure_ascii=False
    )

    prompt = f"""
{PROMPT_ANALYSIS}

Initial caption:
{initial_caption}

Similar historical posts:
{similar_posts_text}
"""

    return call_claude_text(
        prompt=prompt,
        max_tokens=1000,
        temperature=0.4
    )


def generate_final_caption(
    image_bytes: bytes,
    media_type: str,
    product_name: str,
    brand: str,
    initial_caption: str,
    similar_posts: List[Dict[str, Any]],
    analysis: str
) -> str:
    """
    Claude creates final caption using RAG context.
    """
    similar_posts_text = json.dumps(
        similar_posts,
        indent=2,
        ensure_ascii=False
    )

    prompt = f"""
{FINAL_CAPTION_PROMPT}

Product name:
{product_name}

Brand:
{brand}

Initial caption:
{initial_caption}

Similar historical posts:
{similar_posts_text}

Analysis and recommendations:
{analysis}

Create the final social media caption.
"""

    return call_claude_vision(
        image_bytes=image_bytes,
        media_type=media_type,
        prompt=prompt,
        max_tokens=900,
        temperature=0.6
    )