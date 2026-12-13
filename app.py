import os
import shutil
import tempfile
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Header, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from translator import translate_sermon

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("sermon-translator")

app = FastAPI(
    title="Sinhala Christian Sermon Translator",
    version="1.0.0",
    description="Translate uploaded Sinhala sermon MP4 recordings into English text using Gemini."
)

API_KEY = os.getenv("TRANSLATOR_API_KEY", "")


def remove_temp_dir(path: str):
    shutil.rmtree(path, ignore_errors=True)


@app.get("/health")
def health():
    return {"status": "healthy", "service": "sermon-translator"}


@app.post("/translate")
async def translate(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    x_api_key: str = Header(default="", alias="X-API-Key"),
):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key.")

    original_name = Path(file.filename or "sermon.mp4").name
    if Path(original_name).suffix.lower() != ".mp4":
        raise HTTPException(status_code=400, detail="Please upload an MP4 file.")

    temp_dir = tempfile.mkdtemp(prefix="sermon-")
    input_path = os.path.join(temp_dir, original_name)

    try:
        max_bytes = int(os.getenv("MAX_UPLOAD_MB", "1000")) * 1024 * 1024
        total = 0
        with open(input_path, "wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds MAX_UPLOAD_MB={os.getenv('MAX_UPLOAD_MB', '1000')}."
                    )
                destination.write(chunk)

        if total == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        logger.info("Received %s (%s bytes)", original_name, total)
        output_path = translate_sermon(input_path, temp_dir)

        # FileResponse sends the file first, then removes the temporary directory.
        background_tasks.add_task(remove_temp_dir, temp_dir)
        return FileResponse(
            path=output_path,
            media_type="text/plain; charset=utf-8",
            filename=f"{Path(original_name).stem}_ts.txt",
            background=background_tasks,
        )

    except HTTPException:
        remove_temp_dir(temp_dir)
        raise
    except Exception as exc:
        logger.exception("Translation failed for %s", original_name)
        remove_temp_dir(temp_dir)
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(exc)}")
    finally:
        await file.close()
