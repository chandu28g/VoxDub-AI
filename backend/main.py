from pathlib import Path
import subprocess

import whisper
from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="VoxDub-AI")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
}

# Load Whisper model once when the backend starts
whisper_model = whisper.load_model("tiny")


@app.get("/")
def home():
    return {
        "message": "VoxDub-AI backend is running!",
        "status": "success"
    }


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {extension}"
        )

    safe_filename = Path(file.filename).name
    video_path = UPLOAD_DIR / safe_filename

    with video_path.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    return {
        "message": "Video uploaded successfully!",
        "filename": safe_filename,
        "path": str(video_path)
    }


@app.post("/extract-audio")
def extract_audio(filename: str):
    video_path = UPLOAD_DIR / Path(filename).name

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video file not found in uploads folder."
        )

    audio_filename = f"{video_path.stem}.wav"
    audio_path = OUTPUT_DIR / audio_filename

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail="FFmpeg failed to extract audio."
            )

    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg was not found on the system."
        )

    return {
        "message": "Audio extracted successfully!",
        "audio_filename": audio_filename,
        "audio_path": str(audio_path)
    }


@app.post("/transcribe")
def transcribe(filename: str):
    audio_path = OUTPUT_DIR / Path(filename).name

    if not audio_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found in outputs folder."
        )

    try:
        result = whisper_model.transcribe(
            str(audio_path),
            fp16=False
        )

        return {
            "message": "Transcription successful!",
            "filename": audio_path.name,
            "language": result.get("language"),
            "text": result.get("text", "").strip()
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(e)}"
        )