import json
from typing import Any, Dict

import boto3
from botocore.config import Config

from config import AWS_REGION, S3_BUCKET, PRESIGNED_URL_EXPIRATION


s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
    config=Config(retries={"max_attempts": 3})
)


def upload_bytes_to_s3(
    data: bytes,
    key: str,
    content_type: str
) -> str:
    """
    Upload bytes to S3 and return s3:// URI.
    """
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=data,
        ContentType=content_type
    )

    return f"s3://{S3_BUCKET}/{key}"


def upload_json_to_s3(
    data: Dict[str, Any],
    key: str
) -> str:
    """
    Upload JSON object to S3 and return s3:// URI.
    """
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=json.dumps(data, indent=2).encode("utf-8"),
        ContentType="application/json"
    )

    return f"s3://{S3_BUCKET}/{key}"


def download_bytes_from_s3_uri(s3_uri: str) -> bytes:
    """
    Download file from S3 URI and return bytes.
    Example: s3://bucket/key.png
    """
    bucket, key = parse_s3_uri(s3_uri)

    response = s3.get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def parse_s3_uri(s3_uri: str):
    """
    Convert s3://bucket/key into bucket and key.
    """
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    path = s3_uri.replace("s3://", "", 1)
    bucket, key = path.split("/", 1)

    return bucket, key


def create_presigned_url(key: str) -> str:
    """
    Create temporary URL for frontend to display image.
    """
    return s3.generate_presigned_url(
        ClientMethod="get_object",
        Params={
            "Bucket": S3_BUCKET,
            "Key": key
        },
        ExpiresIn=PRESIGNED_URL_EXPIRATION
    )


def s3_uri_to_key(s3_uri: str) -> str:
    """
    Convert s3://bucket/path/file.png to path/file.png.
    """
    bucket, key = parse_s3_uri(s3_uri)

    if bucket != S3_BUCKET:
        raise ValueError(
            f"S3 URI bucket {bucket} does not match expected bucket {S3_BUCKET}"
        )

    return key