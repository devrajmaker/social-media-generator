import json
import os
import boto3


AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")
ENDPOINT_NAME = os.getenv(
    "SAGEMAKER_ENDPOINT_NAME",
    "social-media-qwen-image-edit-endpoint"
)

S3_BUCKET = os.getenv("S3_BUCKET", "social-media-generator-sadique")

runtime = boto3.client("sagemaker-runtime", region_name=AWS_REGION)


def main():
    payload = {
        "request_id": "qwen-test-001",
        "input_s3_uri": f"s3://{S3_BUCKET}/uploads/test/qwen-input.png",
        "output_s3_uri": f"s3://{S3_BUCKET}/generated-images/test/qwen-output.png",
        "prompt": (
            "Create a premium product marketing image. Keep the original product mostly unchanged. "
            "Improve only the background into a luxury hotel lobby with warm golden lighting, "
            "marble reflections, soft shadows, and high-end editorial photography style."
        ),
        "negative_prompt": "blurry, distorted product, watermark, extra logo, bad quality",
        "num_inference_steps": 25,
        "true_cfg_scale": 4.0,
        "seed": 0
    }

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload)
    )

    result = json.loads(response["Body"].read().decode("utf-8"))

    print("SageMaker response:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()