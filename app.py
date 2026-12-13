import os
import shutil
import tempfile
import logging
import re
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, Header, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from translator import translate_sermon

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("sermon-translator")

app = FastAPI(
    title="Sinhala Christian Sermon Translator",
    version="1.0.0",
    description="Translate uploaded Sinhala sermon MP4 recordings into English text using Gemini."
)

API_KEY = os.getenv("TRANSLATOR_API_KEY", "")

# Audio/video containers FFmpeg can decode; includes WhatsApp audio (.m4a) and voice notes (.opus/.ogg).
ALLOWED_EXTENSIONS = {
    ".mp4", ".m4a", ".mov", ".mkv", ".webm", ".3gp",
    ".mp3", ".aac", ".wav", ".ogg", ".opus", ".oga", ".flac", ".amr", ".wma",
}


def remove_temp_dir(path: str):
    shutil.rmtree(path, ignore_errors=True)


@app.get("/health")
def health():
    return {"status": "healthy", "service": "sermon-translator"}


def _filename_from_headers(request: Request) -> str:
    """Filename for a raw-body upload: ?filename=, X-Filename, or Content-Disposition."""
    name = request.query_params.get("filename") or request.headers.get("x-filename")
    if not name:
        disposition = request.headers.get("content-disposition", "")
        match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition, re.IGNORECASE)
        if match:
            name = unquote(match.group(1))
    return Path(name or "sermon.mp4").name


@app.post("/translate")
async def translate(
    request: Request,
    background_tasks: BackgroundTasks,
    x_api_key: str = Header(default="", alias="X-API-Key"),
):
    """Accepts the MP4 either as multipart form-data (any field name; the first
    file part is used) or as a raw binary request body."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key.")

    max_mb = os.getenv("MAX_UPLOAD_MB", "1000")
    max_bytes = int(max_mb) * 1024 * 1024
    content_type = request.headers.get("content-type", "").lower()

    upload = None
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = next((v for v in form.values() if isinstance(v, StarletteUploadFile)), None)
        if upload is None:
            received = [f"{k} (text, {len(str(v))} chars)" for k, v in form.multi_items()] or ["nothing"]
            logger.warning("Form-data without a file part. Received: %s", ", ".join(received))
            raise HTTPException(
                status_code=400,
                detail="No file found in the form-data body. Received: " + ", ".join(received) + ". "
                       "In n8n, set Body Content Type to 'n8n Binary File' and Input Data Field Name "
                       "to the form's binary property (e.g. Sermon_MP4).",
            )
        original_name = Path(upload.filename or "sermon.mp4").name
    else:
        original_name = _filename_from_headers(request)

    if Path(original_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{original_name}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    temp_dir = tempfile.mkdtemp(prefix="sermon-")
    input_path = os.path.join(temp_dir, original_name)

    try:
        total = 0
        with open(input_path, "wb") as destination:
            if upload is not None:
                chunks = _iter_upload(upload)
            else:
                chunks = request.stream()
            async for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Upload exceeds MAX_UPLOAD_MB={max_mb}.")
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
        if upload is not None:
            await upload.close()


async def _iter_upload(upload: StarletteUploadFile):
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        yield chunk
