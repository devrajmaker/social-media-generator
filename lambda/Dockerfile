FROM public.ecr.aws/lambda/python:3.11

WORKDIR ${LAMBDA_TASK_ROOT}

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY lambda_function.py .
COPY config.py .
COPY bedrock_utils.py .
COPY sagemaker_qwen_utils.py .
COPY knowledge_base_utils.py .
COPY s3_utils.py .
COPY image_utils.py .
COPY prompts.py .
COPY retry_utils.py .

CMD ["lambda_function.lambda_handler"]