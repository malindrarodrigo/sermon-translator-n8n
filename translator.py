import os
import time
import logging
from pathlib import Path
from typing import Optional

from pydub import AudioSegment
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PROMPT_PATH = Path(__file__).parent / "prompts" / "sermon_translation.txt"

client = genai.Client(api_key=GEMINI_API_KEY)


def load_translation_prompt() -> str:
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"Translation prompt not found: {PROMPT_PATH}")
    return PROMPT_PATH.read_text(encoding="utf-8")


def process_audio(file_path: str, prompt: Optional[str] = None) -> str:
    """Upload one audio segment to Gemini and translate it using the full sermon prompt."""
    prompt = prompt or load_translation_prompt()
    logger.info("Uploading audio segment to Gemini: %s", file_path)

    uploaded_file = client.files.upload(file=file_path)
    deadline = time.time() + int(os.getenv("GEMINI_FILE_PROCESS_TIMEOUT_SECONDS", "1800"))

    while uploaded_file.state == types.FileState.PROCESSING:
        if time.time() > deadline:
            raise TimeoutError(f"Gemini file processing timed out: {file_path}")
        time.sleep(5)
        uploaded_file = client.files.get(name=uploaded_file.name)

    if uploaded_file.state == types.FileState.FAILED:
        raise RuntimeError(f"Gemini file processing failed: {file_path}")

    max_attempts = int(os.getenv("GEMINI_GENERATION_ATTEMPTS", "3"))
    last_reason = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[prompt, uploaded_file],
            )
            if response.text and response.text.strip():
                return response.text.strip()

            if response.candidates:
                last_reason = str(response.candidates[0].finish_reason)
            logger.warning("Empty Gemini response on attempt %s/%s (%s)",
                           attempt, max_attempts, last_reason)
        except Exception:
            logger.exception("Gemini generation attempt %s/%s failed",
                             attempt, max_attempts)
            if attempt == max_attempts:
                raise

        if attempt < max_attempts:
            time.sleep(min(5 * attempt, 20))

    raise RuntimeError(
        f"Gemini returned no translation after {max_attempts} attempts. "
        f"Finish reason: {last_reason}"
    )


def translate_sermon(input_path: str, output_dir: str) -> str:
    """
    Preserve the original processing logic:
    - Load MP4 audio.
    - Split at the midpoint into two sequential parts.
    - Export both parts as MP3.
    - Translate each part independently with the same complete prompt.
    - Combine Part 1 followed by Part 2.
    - Save <original-name>_ts.txt.
    """
    input_path = str(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting audio from %s", input_path)
    # No forced format: FFmpeg detects MP4, M4A (WhatsApp audio), OGG/Opus voice notes, MP3, etc.
    audio = AudioSegment.from_file(input_path)

    if len(audio) < 2000:
        raise ValueError("The uploaded recording is too short or contains no usable audio.")

    midpoint = len(audio) // 2
    part_paths = [
        output_dir / "part1.mp3",
        output_dir / "part2.mp3",
    ]

    audio[:midpoint].export(str(part_paths[0]), format="mp3")
    audio[midpoint:].export(str(part_paths[1]), format="mp3")

    # Use the same full translation prompt for both halves.
    prompt = load_translation_prompt()
    part1_text = process_audio(str(part_paths[0]), prompt)
    part2_text = process_audio(str(part_paths[1]), prompt)

    full_sermon = part1_text.rstrip() + "\n\n" + part2_text.lstrip()
    output_path = output_dir / f"{Path(input_path).stem}_ts.txt"
    output_path.write_text(full_sermon, encoding="utf-8")

    logger.info("Translation completed: %s", output_path)
    return str(output_path)


def generate_image_prompts(full_sermon_text: str) -> str:
    """Retained from the original script. Optional and disabled by default."""
    image_prompt = f"""
Analyze the following sermon text and create exactly 3 highly detailed image
generation prompts that capture the core themes, stories, or metaphors of the
entire message. Make each prompt highly visual, descriptive, and ready to copy
into an AI image generator.

Format strictly as:
Image 1: [Detailed description of the first scene]
Image 2: [Detailed description of the second scene]
Image 3: [Detailed description of the third scene]

Sermon Text:
{full_sermon_text}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=image_prompt,
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty image-prompt response.")
    return response.text
