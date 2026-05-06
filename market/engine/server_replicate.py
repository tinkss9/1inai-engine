"""
FastAPI server with Replicate SDXL integration (simpler, no device mapping issues)
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
from datetime import datetime
import logging
from pathlib import Path
import requests
from PIL import Image
import io
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="1INAI Content Engine", version="1.0.0")

REPLICATE_API_BASE = "https://api.replicate.com/v1"
REPLICATE_MODEL = os.getenv("REPLICATE_MODEL", "black-forest-labs/flux-schnell")
REPLICATE_TIMEOUT_SECONDS = int(os.getenv("REPLICATE_TIMEOUT_SECONDS", "90"))
REPLICATE_WAIT_SECONDS = min(int(os.getenv("REPLICATE_WAIT_SECONDS", "60")), 60)

# Ensure generated_images directory exists
Path("generated_images").mkdir(exist_ok=True)

# Mount static files for serving generated images
if os.path.exists("generated_images"):
    app.mount("/images", StaticFiles(directory="generated_images"), name="images")

class ImageRequest(BaseModel):
    prompt: str
    width: int = 1080
    height: int = 1080
    style: str = "photorealistic"
    customer_id: str = "test"

@app.get("/v1/health")
def health():
    replicate_key = os.getenv("REPLICATE_API_TOKEN", "")
    return {
        "status": "healthy",
        "engine": "replicate",
        "replicate_configured": bool(replicate_key),
        "replicate_model": REPLICATE_MODEL,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/v1/image/generate")
async def generate_image(req: ImageRequest, background_tasks: BackgroundTasks):
    content_id = f"image-{datetime.utcnow().timestamp()}"
    try:
        logger.info(f"Image generation requested: {content_id} | prompt: {req.prompt}")

        # Get Replicate API key
        replicate_token = os.getenv("REPLICATE_API_TOKEN")
        if not replicate_token:
            logger.warning("REPLICATE_API_TOKEN not set, using placeholder image")
            # Generate placeholder
            image = _generate_placeholder(req.prompt, req.width, req.height)
        else:
            logger.info(f"Calling Replicate API for image generation")
            image = _generate_with_replicate(req.prompt, req.width, req.height, replicate_token)

        # Save to local storage
        output_dir = Path(f"generated_images/{req.customer_id}")
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / f"{content_id}.png"
        image.save(file_path)

        logger.info(f"Image saved to {file_path}")

        # For S3 upload, add to background tasks if AWS is configured
        if os.getenv("AWS_ACCESS_KEY_ID"):
            background_tasks.add_task(upload_to_s3, str(file_path), req.customer_id, content_id)

        # Return local path
        local_url = f"/images/{req.customer_id}/{content_id}.png"

        return {
            "content_id": content_id,
            "type": "image",
            "url": local_url,
            "dimensions": f"{req.width}x{req.height}",
            "status": "completed",
            "prompt": req.prompt,
            "style": req.style,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Image generation failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

def _generate_with_replicate(prompt: str, width: int, height: int, api_token: str) -> Image.Image:
    """Generate image using Replicate API"""
    prediction = _create_replicate_prediction(
        model=REPLICATE_MODEL,
        api_token=api_token,
        model_input=_replicate_input(prompt, width, height),
    )
    output = _wait_for_replicate_prediction(prediction, api_token)
    img_url = _first_output_url(output)
    response = requests.get(img_url, timeout=60)
    response.raise_for_status()
    image = Image.open(io.BytesIO(response.content)).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image

def _replicate_headers(api_token: str) -> dict:
    return {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Prefer": f"wait={REPLICATE_WAIT_SECONDS}",
        "Cancel-After": f"{REPLICATE_TIMEOUT_SECONDS}s",
    }

def _create_replicate_prediction(model: str, api_token: str, model_input: dict) -> dict:
    owner, name = _split_model(model)
    url = f"{REPLICATE_API_BASE}/models/{owner}/{name}/predictions"
    response = requests.post(
        url,
        headers=_replicate_headers(api_token),
        json={"input": model_input},
        timeout=REPLICATE_WAIT_SECONDS + 10,
    )
    _raise_for_replicate_error(response, "create prediction")
    return response.json()

def _wait_for_replicate_prediction(prediction: dict, api_token: str):
    deadline = time.time() + REPLICATE_TIMEOUT_SECONDS
    while prediction.get("status") in {"starting", "processing"}:
        if time.time() >= deadline:
            raise RuntimeError(f"Replicate prediction timed out: {prediction.get('id')}")
        get_url = prediction.get("urls", {}).get("get")
        if not get_url:
            raise RuntimeError("Replicate prediction did not include a polling URL")
        time.sleep(2)
        response = requests.get(
            get_url,
            headers={"Authorization": f"Bearer {api_token}"},
            timeout=20,
        )
        _raise_for_replicate_error(response, "poll prediction")
        prediction = response.json()

    if prediction.get("status") != "succeeded":
        raise RuntimeError(f"Replicate prediction failed: {prediction.get('error') or prediction.get('status')}")
    return prediction.get("output")

def _replicate_input(prompt: str, width: int, height: int) -> dict:
    if REPLICATE_MODEL == "black-forest-labs/flux-schnell":
        return {
            "prompt": prompt,
            "aspect_ratio": _aspect_ratio(width, height),
            "num_outputs": 1,
            "num_inference_steps": 4,
            "output_format": "png",
            "output_quality": 100,
            "go_fast": True,
            "megapixels": "1",
        }
    return {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_outputs": 1,
    }

def _aspect_ratio(width: int, height: int) -> str:
    ratio = width / height
    options = {
        "1:1": 1.0,
        "16:9": 16 / 9,
        "9:16": 9 / 16,
        "4:3": 4 / 3,
        "3:4": 3 / 4,
        "3:2": 3 / 2,
        "2:3": 2 / 3,
    }
    return min(options, key=lambda key: abs(options[key] - ratio))

def _split_model(model: str) -> tuple[str, str]:
    parts = model.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("REPLICATE_MODEL must use owner/model format, e.g. black-forest-labs/flux-schnell")
    return parts[0], parts[1]

def _raise_for_replicate_error(response: requests.Response, action: str) -> None:
    if response.ok:
        return
    try:
        error = response.json()
    except ValueError:
        error = response.text
    raise RuntimeError(f"Replicate {action} failed with HTTP {response.status_code}: {error}")

def _first_output_url(output) -> str:
    if isinstance(output, list) and output:
        return str(output[0])
    if isinstance(output, str):
        return output
    raise RuntimeError("Replicate prediction did not return an image URL")

def _generate_placeholder(prompt: str, width: int, height: int) -> Image.Image:
    """Generate a placeholder image with text"""
    from PIL import ImageDraw, ImageFont

    # Create gradient-like background
    image = Image.new('RGB', (width, height), color='#0f1419')
    draw = ImageDraw.Draw(image)

    # Add text
    text_lines = [
        "AI Generated Image",
        f"Prompt: {prompt[:40]}..." if len(prompt) > 40 else f"Prompt: {prompt}",
        "(Set REPLICATE_API_TOKEN for real generation)"
    ]

    y_offset = 50
    for line in text_lines:
        draw.text((50, y_offset), line, fill='#00d4ff')
        y_offset += 60

    return image

def upload_to_s3(file_path: str, customer_id: str, content_id: str):
    """Background task to upload to S3"""
    try:
        import boto3
        s3 = boto3.client("s3")
        bucket = "inai-market-media-545587707811"
        key = f"images/{customer_id}/{content_id}.png"
        s3.upload_file(file_path, bucket, key)
        logger.info(f"Uploaded to s3://{bucket}/{key}")
    except Exception as e:
        logger.error(f"S3 upload failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
