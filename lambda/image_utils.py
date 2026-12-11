import base64
import io
from typing import Tuple

from PIL import Image

from config import DEFAULT_IMAGE_SIZE


def decode_base64_image(image_base64: str) -> bytes:
    """
    Decode base64 image from frontend.
    Handles normal base64 and data URL base64.
    """
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]

    return base64.b64decode(image_base64)


def encode_image_to_base64(image_bytes: bytes) -> str:
    """
    Convert image bytes to base64 string.
    """
    return base64.b64encode(image_bytes).decode("utf-8")


def detect_image_content_type(image_bytes: bytes) -> str:
    """
    Detect image type using Pillow.
    """
    image = Image.open(io.BytesIO(image_bytes))

    if image.format == "PNG":
        return "image/png"

    if image.format in ["JPEG", "JPG"]:
        return "image/jpeg"

    if image.format == "WEBP":
        return "image/webp"

    return "image/png"


def normalize_image_to_png(image_bytes: bytes) -> bytes:
    """
    Convert uploaded image to PNG.
    This makes SageMaker input consistent.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    output = io.BytesIO()
    image.save(output, format="PNG")

    return output.getvalue()


def prepare_positioned_image(
    image_bytes: bytes,
    position: str = "center",
    canvas_size: int = DEFAULT_IMAGE_SIZE
) -> bytes:
    """
    Create a square 1024x1024 image and place product on it.

    This is where Python handles positioning.

    Supported positions:
    - center
    - left
    - right
    - top
    - bottom
    """
    product = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    canvas = Image.new(
        "RGBA",
        (canvas_size, canvas_size),
        (255, 255, 255, 0)
    )

    # Resize product so it fits nicely in canvas
    max_product_width = int(canvas_size * 0.55)
    max_product_height = int(canvas_size * 0.70)

    product.thumbnail(
        (max_product_width, max_product_height),
        Image.LANCZOS
    )

    pw, ph = product.size

    if position == "left":
        x = int(canvas_size * 0.15)
        y = int((canvas_size - ph) / 2)

    elif position == "right":
        x = int(canvas_size * 0.85 - pw)
        y = int((canvas_size - ph) / 2)

    elif position == "top":
        x = int((canvas_size - pw) / 2)
        y = int(canvas_size * 0.12)

    elif position == "bottom":
        x = int((canvas_size - pw) / 2)
        y = int(canvas_size * 0.82 - ph)

    else:
        x = int((canvas_size - pw) / 2)
        y = int((canvas_size - ph) / 2)

    canvas.alpha_composite(product, (x, y))

    # White background for model input
    background = Image.new(
        "RGB",
        (canvas_size, canvas_size),
        (255, 255, 255)
    )
    background.paste(canvas, mask=canvas.split()[3])

    output = io.BytesIO()
    background.save(output, format="PNG")

    return output.getvalue()


def composite_original_product_back(
    original_positioned_bytes: bytes,
    qwen_output_bytes: bytes
) -> bytes:
    """
    Basic product preservation step.

    For now this function returns Qwen output directly.

    Later, if needed, we can improve this with a proper product mask:
    - create mask from original product
    - paste original product back on Qwen output
    """
    return qwen_output_bytes