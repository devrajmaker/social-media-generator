import os
import time
import boto3
from botocore.exceptions import ClientError


AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")

SAGEMAKER_ROLE_ARN = os.getenv(
    "SAGEMAKER_ROLE_ARN",
    "arn:aws:iam::097279985955:role/social-media-sagemaker-qwen-role"
)

IMAGE_URI = os.getenv(
    "SAGEMAKER_IMAGE_URI",
    "097279985955.dkr.ecr.ap-northeast-1.amazonaws.com/social-media-qwen-inference:latest"
)

MODEL_NAME = os.getenv(
    "SAGEMAKER_MODEL_NAME",
    "social-media-qwen-image-edit-model"
)

ENDPOINT_CONFIG_NAME = os.getenv(
    "SAGEMAKER_ENDPOINT_CONFIG_NAME",
    "social-media-qwen-image-edit-config"
)

ENDPOINT_NAME = os.getenv(
    "SAGEMAKER_ENDPOINT_NAME",
    "social-media-qwen-image-edit-endpoint"
)

# Change this if your quota/region supports a different GPU instance.
# Qwen-Image-Edit is large, so small CPU/GPU instances are not recommended.
INSTANCE_TYPE = os.getenv("SAGEMAKER_INSTANCE_TYPE", "ml.g6e.4xlarge")

sagemaker = boto3.client("sagemaker", region_name=AWS_REGION)


def safe_delete_endpoint(endpoint_name: str):
    try:
        print(f"Checking existing endpoint: {endpoint_name}")
        sagemaker.describe_endpoint(EndpointName=endpoint_name)

        print(f"Deleting existing endpoint: {endpoint_name}")
        sagemaker.delete_endpoint(EndpointName=endpoint_name)

        while True:
            try:
                response = sagemaker.describe_endpoint(EndpointName=endpoint_name)
                print("Endpoint status:", response["EndpointStatus"])
                time.sleep(30)
            except ClientError:
                print("Old endpoint deleted.")
                break

    except ClientError:
        print("No existing endpoint found.")


def safe_delete_endpoint_config(config_name: str):
    try:
        print(f"Deleting old endpoint config: {config_name}")
        sagemaker.delete_endpoint_config(EndpointConfigName=config_name)
    except ClientError:
        print("No old endpoint config found.")


def safe_delete_model(model_name: str):
    try:
        print(f"Deleting old model: {model_name}")
        sagemaker.delete_model(ModelName=model_name)
    except ClientError:
        print("No old model found.")


def create_model():
    print("Creating SageMaker model...")

    sagemaker.create_model(
        ModelName=MODEL_NAME,
        ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
        PrimaryContainer={
            "Image": IMAGE_URI,
            "Environment": {
                "AWS_REGION": AWS_REGION,
                "MODEL_ID": "Qwen/Qwen-Image-Edit",
                "DEVICE_MAP": "cuda",
                "ENABLE_CPU_OFFLOAD": "false"
            }
        }
    )

    print("Model created:", MODEL_NAME)


def create_endpoint_config():
    print("Creating endpoint config...")

    sagemaker.create_endpoint_config(
        EndpointConfigName=ENDPOINT_CONFIG_NAME,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": MODEL_NAME,
                "InitialInstanceCount": 1,
                "InstanceType": INSTANCE_TYPE,
                "InitialVariantWeight": 1.0,
                "VolumeSizeInGB": 300,
                "ModelDataDownloadTimeoutInSeconds": 1800,
                "ContainerStartupHealthCheckTimeoutInSeconds": 1800
            }
        ]
    )

    print("Endpoint config created:", ENDPOINT_CONFIG_NAME)


def create_endpoint():
    print("Creating endpoint...")
    print("This can take 15–40+ minutes because the model is large.")

    sagemaker.create_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=ENDPOINT_CONFIG_NAME
    )

    while True:
        response = sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)
        status = response["EndpointStatus"]
        print("Endpoint status:", status)

        if status == "InService":
            print("Endpoint is ready:", ENDPOINT_NAME)
            return

        if status == "Failed":
            print("Endpoint failed.")
            print(response.get("FailureReason", "No failure reason found."))
            return

        time.sleep(60)


def main():
    print("AWS_REGION:", AWS_REGION)
    print("IMAGE_URI:", IMAGE_URI)
    print("MODEL_NAME:", MODEL_NAME)
    print("ENDPOINT_CONFIG_NAME:", ENDPOINT_CONFIG_NAME)
    print("ENDPOINT_NAME:", ENDPOINT_NAME)
    print("INSTANCE_TYPE:", INSTANCE_TYPE)

    safe_delete_endpoint(ENDPOINT_NAME)
    safe_delete_endpoint_config(ENDPOINT_CONFIG_NAME)
    safe_delete_model(MODEL_NAME)

    create_model()
    create_endpoint_config()
    create_endpoint()


if __name__ == "__main__":
    main()