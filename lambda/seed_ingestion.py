import base64
import json
import mimetypes
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

import boto3
from botocore.config import Config


AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")
S3_BUCKET = os.getenv("S3_BUCKET", "social-media-generator-sadique")

CLAUDE_MODEL_ID = os.getenv(
    "CLAUDE_MODEL_ID",
    "jp.anthropic.claude-sonnet-4-6"
)

LOCAL_SEED_DIR = Path(
    os.getenv("LOCAL_SEED_DIR", "../seed-data")
).resolve()

START_KB_SYNC = os.getenv("START_KB_SYNC", "false").lower() == "true"
KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID", "")
DATA_SOURCE_ID = os.getenv("DATA_SOURCE_ID", "")

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

bedrock_runtime = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    config=Config(
        read_timeout=300,
        connect_timeout=30,
        retries={"max_attempts": 3}
    )
)

s3 = boto3.client("s3", region_name=AWS_REGION)
bedrock_agent = boto3.client("bedrock-agent", region_name=AWS_REGION)


def detect_media_type(file_path: Path) -> str:
    media_type, _ = mimetypes.guess_type(str(file_path))

    if media_type in {"image/png", "image/jpeg", "image/webp"}:
        return media_type

    if file_path.suffix.lower() == ".jpg":
        return "image/jpeg"

    raise ValueError(f"Unsupported image type: {file_path}")


def image_to_base64(file_path: Path) -> str:
    with open(file_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def call_claude_for_seed_post(
    image_base64: str,
    media_type: str,
    product_category: str,
    image_name: str
) -> Dict[str, Any]:
    prompt = f"""
You are creating seed data for a social media content generation Knowledge Base.

The image is a product image from this category:
{product_category}

Image file name:
{image_name}

Create a realistic social media post record for this product.

Return ONLY valid JSON with this structure:
{{
  "product_category": "...",
  "image_name": "...",
  "product_description": "...",
  "brand_tone": "...",
  "scene_style": "...",
  "post_text": "...",
  "hashtags": ["...", "...", "..."],
  "marketing_keywords": ["...", "...", "..."]
}}

Rules:
- Do not mention that you are an AI.
- Do not say you cannot identify the brand.
- If brand is not visible, use generic premium product wording.
- Keep the post useful for future retrieval.
- Make post_text natural and social-media-ready.
- Use product category, visual style, color, mood, and marketing tone.
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 700,
        "temperature": 0.5,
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
                        "text": prompt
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

    text_parts: List[str] = []
    for block in response_body.get("content", []):
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))

    raw_text = "\n".join(text_parts).strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback in case Claude returns text around JSON
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(f"Claude did not return JSON. Raw response: {raw_text}")

        return json.loads(raw_text[start:end])


def upload_image_to_s3(
    file_path: Path,
    product_category: str,
    image_name: str,
    media_type: str
) -> str:
    s3_key = f"seed-images/{product_category}/{image_name}"

    with open(file_path, "rb") as image_file:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=s3_key,
            Body=image_file,
            ContentType=media_type
        )

    return s3_key


def upload_seed_json_to_s3(
    seed_record: Dict[str, Any],
    product_category: str,
    image_name: str
) -> str:
    base_name = Path(image_name).stem
    s3_key = f"kb-source/{product_category}/{base_name}.json"

    seed_record["s3_seed_image_key"] = f"seed-images/{product_category}/{image_name}"
    seed_record["created_at"] = datetime.now(timezone.utc).isoformat()
    seed_record["source"] = "seed_ingestion"
    seed_record["document_type"] = "historical_social_media_post"

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=s3_key,
        Body=json.dumps(seed_record, indent=2).encode("utf-8"),
        ContentType="application/json"
    )

    return s3_key


def list_seed_images() -> List[Path]:
    if not LOCAL_SEED_DIR.exists():
        raise FileNotFoundError(f"Seed folder not found: {LOCAL_SEED_DIR}")

    image_paths: List[Path] = []

    for category_folder in LOCAL_SEED_DIR.iterdir():
        if not category_folder.is_dir():
            continue

        for file_path in category_folder.iterdir():
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(file_path)

    return sorted(image_paths)


def start_kb_sync_if_enabled() -> None:
    if not START_KB_SYNC:
        print("START_KB_SYNC=false, skipping Knowledge Base sync.")
        return

    if not KNOWLEDGE_BASE_ID or not DATA_SOURCE_ID:
        print("Knowledge Base ID or Data Source ID missing. Skipping sync.")
        return

    print("Starting Knowledge Base ingestion job...")

    response = bedrock_agent.start_ingestion_job(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        dataSourceId=DATA_SOURCE_ID
    )

    ingestion_job_id = response["ingestionJob"]["ingestionJobId"]
    print(f"Started ingestion job: {ingestion_job_id}")


def main() -> None:
    print("Seed ingestion started")
    print(f"AWS_REGION: {AWS_REGION}")
    print(f"S3_BUCKET: {S3_BUCKET}")
    print(f"CLAUDE_MODEL_ID: {CLAUDE_MODEL_ID}")
    print(f"LOCAL_SEED_DIR: {LOCAL_SEED_DIR}")

    image_paths = list_seed_images()

    if not image_paths:
        print("No seed images found.")
        return

    print(f"Found {len(image_paths)} seed images.")

    success_count = 0
    failed_count = 0

    for file_path in image_paths:
        product_category = file_path.parent.name
        image_name = file_path.name

        print("\n----------------------------------------")
        print(f"Processing: {product_category}/{image_name}")

        try:
            media_type = detect_media_type(file_path)
            image_base64 = image_to_base64(file_path)

            seed_record = call_claude_for_seed_post(
                image_base64=image_base64,
                media_type=media_type,
                product_category=product_category,
                image_name=image_name
            )

            image_s3_key = upload_image_to_s3(
                file_path=file_path,
                product_category=product_category,
                image_name=image_name,
                media_type=media_type
            )

            json_s3_key = upload_seed_json_to_s3(
                seed_record=seed_record,
                product_category=product_category,
                image_name=image_name
            )

            print(f"Uploaded image: s3://{S3_BUCKET}/{image_s3_key}")
            print(f"Uploaded JSON:  s3://{S3_BUCKET}/{json_s3_key}")

            success_count += 1

            # Small delay to reduce throttling risk
            time.sleep(1)

        except Exception as exc:
            failed_count += 1
            print(f"FAILED: {product_category}/{image_name}")
            print(f"Reason: {exc}")

    print("\n========================================")
    print("Seed ingestion finished")
    print(f"Success: {success_count}")
    print(f"Failed:  {failed_count}")
    print("========================================")

    start_kb_sync_if_enabled()


if __name__ == "__main__":
    main()