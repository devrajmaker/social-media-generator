import json
import os
import traceback
from pathlib import Path
from typing import Tuple

import boto3
import torch
from flask import Flask, request, jsonify
from PIL import Image

# Qwen model loading
try:
    from diffusers import QwenImageEditPipeline
except Exception:
    QwenImageEditPipeline = None

from diffusers import DiffusionPipeline


AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen-Image-Edit")
DEVICE_MAP = os.getenv("DEVICE_MAP", "cuda")
ENABLE_CPU_OFFLOAD = os.getenv("ENABLE_CPU_OFFLOAD", "false").lower() == "true"

s3 = boto3.client("s3", region_name=AWS_REGION)

app = Flask(__name__)

pipeline = None
model_loaded = False
load_error = None


def parse_s3_uri(s3_uri: str) -> Tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    path = s3_uri.replace("s3://", "", 1)
    bucket, key = path.split("/", 1)
    return bucket, key


def download_from_s3(s3_uri: str, local_path: str) -> None:
    bucket, key = parse_s3_uri(s3_uri)
    s3.download_file(bucket, key, local_path)


def upload_to_s3(local_path: str, s3_uri: str) -> None:
    bucket, key = parse_s3_uri(s3_uri)
    s3.upload_file(
        local_path,
        bucket,
        key,
        ExtraArgs={"ContentType": "image/png"}
    )


def load_qwen_pipeline():
    global pipeline, model_loaded, load_error

    if model_loaded and pipeline is not None:
        return pipeline

    try:
        print(f"Loading model: {MODEL_ID}")
        print(f"DEVICE_MAP: {DEVICE_MAP}")
        print(f"ENABLE_CPU_OFFLOAD: {ENABLE_CPU_OFFLOAD}")

        if QwenImageEditPipeline is not None:
            pipe = QwenImageEditPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.bfloat16
            )
        else:
            pipe = DiffusionPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.bfloat16
            )

        if ENABLE_CPU_OFFLOAD:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")

        pipe.set_progress_bar_config(disable=True)

        pipeline = pipe
        model_loaded = True
        load_error = None

        print("Qwen-Image-Edit pipeline loaded successfully.")
        return pipeline

    except Exception as exc:
        load_error = str(exc)
        print("Model loading failed:")
        print(traceback.format_exc())
        raise


@app.route("/ping", methods=["GET"])
def ping():
    try:
        load_qwen_pipeline()
        return jsonify({"status": "healthy", "model_loaded": True}), 200
    except Exception as exc:
        return jsonify({
            "status": "unhealthy",
            "error": str(exc),
            "load_error": load_error
        }), 500


@app.route("/invocations", methods=["POST"])
def invocations():
    try:
        payload = request.get_json(force=True)

        input_s3_uri = payload["input_s3_uri"]
        output_s3_uri = payload["output_s3_uri"]
        prompt = payload["prompt"]

        negative_prompt = payload.get(
            "negative_prompt",
            "blurry, distorted product, bad quality, watermark, extra logo, unreadable text"
        )

        num_inference_steps = int(payload.get("num_inference_steps", 25))
        true_cfg_scale = float(payload.get("true_cfg_scale", 4.0))
        seed = int(payload.get("seed", 0))

        request_id = payload.get("request_id", "qwen-request")

        input_path = f"/tmp/{request_id}_input.png"
        output_path = f"/tmp/{request_id}_output.png"

        print("Received request:")
        print(json.dumps({
            "input_s3_uri": input_s3_uri,
            "output_s3_uri": output_s3_uri,
            "prompt": prompt,
            "num_inference_steps": num_inference_steps,
            "true_cfg_scale": true_cfg_scale,
            "seed": seed
        }, indent=2))

        download_from_s3(input_s3_uri, input_path)

        image = Image.open(input_path).convert("RGB")

        pipe = load_qwen_pipeline()

        generator = torch.manual_seed(seed)

        inputs = {
            "image": image,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": num_inference_steps,
            "true_cfg_scale": true_cfg_scale,
            "generator": generator
        }

        with torch.inference_mode():
            output = pipe(**inputs)

        output_image = output.images[0]
        output_image.save(output_path)

        upload_to_s3(output_path, output_s3_uri)

        return jsonify({
            "status": "success",
            "output_s3_uri": output_s3_uri
        }), 200

    except Exception as exc:
        print("Inference failed:")
        print(traceback.format_exc())

        return jsonify({
            "status": "error",
            "error": str(exc)
        }), 500