import base64
import json
import traceback
import uuid
from datetime import datetime, timezone
from typing import Dict, Any

from config import S3_BUCKET

from image_utils import (
    decode_base64_image,
    detect_image_content_type,
    normalize_image_to_png,
    prepare_positioned_image,
    composite_original_product_back
)

from s3_utils import (
    upload_bytes_to_s3,
    upload_json_to_s3,
    download_bytes_from_s3_uri,
    create_presigned_url,
    s3_uri_to_key
)

from bedrock_utils import (
    refine_prompt_for_image_editing,
    generate_initial_caption,
    analyze_similar_posts,
    generate_final_caption,
    GuardrailBlockedError
)

from knowledge_base import (
    retrieve_similar_posts,
    build_retrieval_query
)

from sagemaker_qwen_utils import call_qwen_image_edit_endpoint


CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,Authorization",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS"
}


def response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    """
    API Gateway Lambda proxy response.
    """
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body)
    }


def parse_event_body(event: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse API Gateway request body.
    """
    raw_body = event.get("body")

    if raw_body is None:
        return {}

    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")

    if isinstance(raw_body, dict):
        return raw_body

    return json.loads(raw_body)


def get_route_info(event: Dict[str, Any]) -> Dict[str, str]:
    """
    Supports API Gateway HTTP API and REST API event shapes.
    """
    request_context = event.get("requestContext", {})

    http_info = request_context.get("http", {})
    method = http_info.get("method") or event.get("httpMethod", "")
    path = event.get("rawPath") or event.get("path", "")

    return {
        "method": method.upper(),
        "path": path
    }


def validate_generate_request(body: Dict[str, Any]) -> None:
    """
    Validate required frontend request fields.
    """
    image_base64 = body.get("image_base64")
    prompt = (
        body.get("scene_prompt")
        or body.get("prompt")
        or body.get("user_prompt")
    )

    if not image_base64:
        raise ValueError("image_base64 is required.")

    if not prompt:
        raise ValueError("scene_prompt or prompt is required.")


def lambda_handler(event, context):
    """
    Main Lambda entry point.
    """
    try:
        route = get_route_info(event)

        if route["method"] == "OPTIONS":
            return response(200, {"message": "CORS preflight OK"})

        if route["path"] == "/health" or route["method"] == "GET":
            return response(
                200,
                {
                    "status": "healthy",
                    "service": "social-media-generator",
                    "image_engine": "sagemaker-qwen-image-edit"
                }
            )

        body = parse_event_body(event)
        validate_generate_request(body)

        request_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        date_prefix = now.strftime("%Y-%m-%d")

        image_base64 = body["image_base64"]

        user_prompt = (
            body.get("scene_prompt")
            or body.get("prompt")
            or body.get("user_prompt")
        )

        product_name = body.get("product_name", "Product")
        brand = body.get("brand", "Brand")
        style = body.get("style", "premium product photography")
        position = body.get("position", "center")

        print("Starting request:", request_id)
        print("Product:", product_name)
        print("Brand:", brand)
        print("Position:", position)

        # 1. Decode uploaded image
        original_image_bytes = decode_base64_image(image_base64)
        original_content_type = detect_image_content_type(original_image_bytes)

        # 2. Normalize image to PNG
        normalized_image_bytes = normalize_image_to_png(original_image_bytes)

        # 3. Upload original image to S3
        original_key = f"uploads/{date_prefix}/{request_id}/original.png"

        original_s3_uri = upload_bytes_to_s3(
            data=normalized_image_bytes,
            key=original_key,
            content_type="image/png"
        )

        # 4. Python handles product positioning
        positioned_image_bytes = prepare_positioned_image(
            image_bytes=normalized_image_bytes,
            position=position
        )

        positioned_key = f"uploads/{date_prefix}/{request_id}/positioned.png"

        positioned_s3_uri = upload_bytes_to_s3(
            data=positioned_image_bytes,
            key=positioned_key,
            content_type="image/png"
        )

        # 5. Claude refines prompt
        refined_prompt = refine_prompt_for_image_editing(
            user_prompt=user_prompt,
            product_name=product_name,
            brand=brand,
            style=style,
            position=position
        )

        print("Refined prompt:", refined_prompt)

        # 6. Call SageMaker Qwen endpoint
        qwen_output_s3_uri = (
            f"s3://{S3_BUCKET}/generated-images/"
            f"{date_prefix}/{request_id}/qwen-output.png"
        )

        qwen_response = call_qwen_image_edit_endpoint(
            request_id=request_id,
            input_s3_uri=positioned_s3_uri,
            output_s3_uri=qwen_output_s3_uri,
            refined_prompt=refined_prompt,
            seed=0
        )

        print("Qwen response:", qwen_response)

        # 7. Download Qwen output image
        qwen_output_bytes = download_bytes_from_s3_uri(qwen_output_s3_uri)

        # 8. Optional product preservation/compositing
        final_image_bytes = composite_original_product_back(
            original_positioned_bytes=positioned_image_bytes,
            qwen_output_bytes=qwen_output_bytes
        )

        # 9. Upload final generated image
        final_image_key = (
            f"generated-images/{date_prefix}/{request_id}/final.png"
        )

        final_image_s3_uri = upload_bytes_to_s3(
            data=final_image_bytes,
            key=final_image_key,
            content_type="image/png"
        )

        generated_image_url = create_presigned_url(final_image_key)

        # 10. Claude creates initial caption
        initial_caption = generate_initial_caption(
            image_bytes=final_image_bytes,
            media_type="image/png",
            product_name=product_name,
            brand=brand,
            user_prompt=user_prompt,
            refined_prompt=refined_prompt
        )

        print("Initial caption:", initial_caption)

        # 11. Retrieve similar posts from Knowledge Base
        retrieval_query = build_retrieval_query(
            product_name=product_name,
            brand=brand,
            user_prompt=user_prompt,
            initial_caption=initial_caption
        )

        similar_posts = retrieve_similar_posts(
            query=retrieval_query,
            top_k=3
        )

        print("Similar posts count:", len(similar_posts))

        # 12. Claude analyzes similar posts
        analysis = analyze_similar_posts(
            initial_caption=initial_caption,
            similar_posts=similar_posts
        )

        # 13. Claude creates final caption
        final_caption = generate_final_caption(
            image_bytes=final_image_bytes,
            media_type="image/png",
            product_name=product_name,
            brand=brand,
            initial_caption=initial_caption,
            similar_posts=similar_posts,
            analysis=analysis
        )

        print("Final caption:", final_caption)

        # 14. Save full metadata
        metadata = {
            "request_id": request_id,
            "created_at": now.isoformat(),
            "product_name": product_name,
            "brand": brand,
            "style": style,
            "position": position,
            "user_prompt": user_prompt,
            "refined_prompt": refined_prompt,
            "image_engine": "sagemaker-qwen-image-edit",
            "sagemaker_qwen_response": qwen_response,
            "s3": {
                "original_image_s3_uri": original_s3_uri,
                "positioned_image_s3_uri": positioned_s3_uri,
                "qwen_output_s3_uri": qwen_output_s3_uri,
                "final_image_s3_uri": final_image_s3_uri
            },
            "initial_caption": initial_caption,
            "retrieval_query": retrieval_query,
            "similar_posts": similar_posts,
            "analysis": analysis,
            "final_caption": final_caption
        }

        metadata_key = f"metadata/{date_prefix}/{request_id}/metadata.json"

        metadata_s3_uri = upload_json_to_s3(
            data=metadata,
            key=metadata_key
        )

        # 15. Save final post JSON for future RAG
        kb_record = {
            "document_type": "generated_social_media_post",
            "request_id": request_id,
            "created_at": now.isoformat(),
            "product_name": product_name,
            "brand": brand,
            "style": style,
            "position": position,
            "user_prompt": user_prompt,
            "refined_prompt": refined_prompt,
            "post_text": final_caption,
            "initial_caption": initial_caption,
            "analysis": analysis,
            "image_s3_uri": final_image_s3_uri,
            "marketing_keywords": [
                product_name,
                brand,
                style,
                user_prompt
            ]
        }

        kb_source_key = f"kb-source/generated/{request_id}.json"

        kb_source_s3_uri = upload_json_to_s3(
            data=kb_record,
            key=kb_source_key
        )

        # 16. Return response to frontend
        return response(
            200,
            {
                "status": "success",
                "request_id": request_id,
                "generated_image_url": generated_image_url,
                "generated_image_s3_uri": final_image_s3_uri,
                "original_image_s3_uri": original_s3_uri,
                "positioned_image_s3_uri": positioned_s3_uri,
                "metadata_s3_uri": metadata_s3_uri,
                "kb_source_s3_uri": kb_source_s3_uri,
                "refined_prompt": refined_prompt,
                "initial_caption": initial_caption,
                "similar_posts": similar_posts,
                "analysis": analysis,
                "final_caption": final_caption
            }
        )

    except GuardrailBlockedError as exc:
        print("Guardrail blocked request:", exc)

        return response(
            400,
            {
                "status": "blocked",
                "message": str(exc)
            }
        )

    except Exception as exc:
        print("Unhandled error:")
        print(traceback.format_exc())

        return response(
            500,
            {
                "status": "error",
                "message": str(exc)
            }
        )