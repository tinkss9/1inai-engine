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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="1INAI Content Engine", version="1.0.0")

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
    import replicate

    replicate.Client(api_token=api_token)

    output = replicate.run(
        "stability-ai/sdxl:39ed52f2a60c3b36b4fe75e5e9bd1cc4aaf65c19f5d3d2c5aabd76be3e4",
        input={
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_outputs": 1,
            "scheduler": "TURBO",
            "num_inference_steps": 1,
        }
    )

    # Download image from URL
    img_url = output[0] if isinstance(output, list) else output
    response = requests.get(img_url)
    return Image.open(io.BytesIO(response.content))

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
