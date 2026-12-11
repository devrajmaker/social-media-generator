import json
from typing import Dict, Any

import boto3
from botocore.config import Config

from config import (
    AWS_REGION,
    SAGEMAKER_ENDPOINT_NAME,
    QWEN_NUM_INFERENCE_STEPS,
    QWEN_TRUE_CFG_SCALE
)


sagemaker_runtime = boto3.client(
    "sagemaker-runtime",
    region_name=AWS_REGION,
    config=Config(
        read_timeout=120,
        connect_timeout=10,
        retries={"max_attempts": 1}
    )
)


class SageMakerQwenError(Exception):
    pass


def call_qwen_image_edit_endpoint(
    request_id: str,
    input_s3_uri: str,
    output_s3_uri: str,
    refined_prompt: str,
    seed: int = 0
) -> Dict[str, Any]:
    """
    Call SageMaker endpoint hosting Qwen-Image-Edit.

    Input:
    - S3 URI of prepared image
    - S3 URI where output should be saved
    - Claude-refined prompt

    Output:
    - JSON response from SageMaker
    """

    if not SAGEMAKER_ENDPOINT_NAME:
        raise SageMakerQwenError("SAGEMAKER_ENDPOINT_NAME is missing.")

    payload = {
        "request_id": request_id,
        "input_s3_uri": input_s3_uri,
        "output_s3_uri": output_s3_uri,
        "prompt": refined_prompt,
        "negative_prompt": (
            "blurry, low quality, distorted product, changed logo, "
            "extra logo, watermark, unreadable text, deformed object"
        ),
        "num_inference_steps": QWEN_NUM_INFERENCE_STEPS,
        "true_cfg_scale": QWEN_TRUE_CFG_SCALE,
        "seed": seed
    }

    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=SAGEMAKER_ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload)
    )

    response_body = response["Body"].read().decode("utf-8")
    result = json.loads(response_body)

    if result.get("status") != "success":
        raise SageMakerQwenError(
            f"Qwen endpoint failed: {json.dumps(result)}"
        )

    return result