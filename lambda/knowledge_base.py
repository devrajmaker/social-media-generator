from typing import List, Dict, Any

import boto3
from botocore.config import Config

from config import AWS_REGION, KNOWLEDGE_BASE_ID
from retry_utils import aws_retry


bedrock_agent_runtime = boto3.client(
    "bedrock-agent-runtime",
    region_name=AWS_REGION,
    config=Config(
        read_timeout=60,
        connect_timeout=10,
        retries={"max_attempts": 3}
    )
)


class KnowledgeBaseError(Exception):
    pass


@aws_retry(max_attempts=3)
def retrieve_similar_posts(
    query: str,
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Retrieve top similar posts from Bedrock Knowledge Base.
    """
    if not KNOWLEDGE_BASE_ID:
        print("KNOWLEDGE_BASE_ID is missing. Returning empty similar posts.")
        return []

    response = bedrock_agent_runtime.retrieve(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        retrievalQuery={
            "text": query
        },
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": top_k
            }
        }
    )

    results = []

    for item in response.get("retrievalResults", []):
        content = item.get("content", {})
        location = item.get("location", {})

        results.append(
            {
                "text": content.get("text", ""),
                "score": item.get("score"),
                "location": location
            }
        )

    return results


def build_retrieval_query(
    product_name: str,
    brand: str,
    user_prompt: str,
    initial_caption: str
) -> str:
    """
    Build query for Knowledge Base retrieval.
    """
    return f"""
Product name: {product_name}
Brand: {brand}
Scene/prompt: {user_prompt}
Initial caption: {initial_caption}

Find similar historical social media posts with matching product type, tone, scene, and marketing style.
""".strip()