import os


AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")

S3_BUCKET = os.getenv("S3_BUCKET", "social-media-generator-sadique")

CLAUDE_MODEL_ID = os.getenv(
    "CLAUDE_MODEL_ID",
    "jp.anthropic.claude-sonnet-4-6"
)

EMBEDDING_MODEL_ID = os.getenv(
    "EMBEDDING_MODEL_ID",
    "amazon.titan-embed-text-v2:0"
)

SAGEMAKER_ENDPOINT_NAME = os.getenv(
    "SAGEMAKER_ENDPOINT_NAME",
    "social-media-qwen-image-edit-endpoint"
)

KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID", "")
DATA_SOURCE_ID = os.getenv("DATA_SOURCE_ID", "")

GUARDRAIL_ID = os.getenv("GUARDRAIL_ID", "")
GUARDRAIL_VERSION = os.getenv("GUARDRAIL_VERSION", "1")

DEFAULT_IMAGE_SIZE = int(os.getenv("DEFAULT_IMAGE_SIZE", "1024"))

QWEN_NUM_INFERENCE_STEPS = int(os.getenv("QWEN_NUM_INFERENCE_STEPS", "25"))
QWEN_TRUE_CFG_SCALE = float(os.getenv("QWEN_TRUE_CFG_SCALE", "4.0"))

PRESIGNED_URL_EXPIRATION = int(
    os.getenv("PRESIGNED_URL_EXPIRATION", "3600")
)