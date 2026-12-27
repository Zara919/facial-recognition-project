
import time
import cv2
import numpy as np

from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
import io

from backend.services.recognition_service import RecognitionService


app = FastAPI(title="LFW Facial Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = None

VIDEO_DIR = Path("outputs/videos")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("startup")
def startup():
    global service
    service = RecognitionService()


@app.get("/")
def home():
    return {"message": "Facial Recognition API is running"}


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": service is not None}


@app.get("/gallery")
def gallery():
    return {"people": service.get_gallery()}


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    start = time.time()
    results = service.recognize_frame(frame)
    latency = (time.time() - start) * 1000

    return {
        "results": results,
        "latency_ms": round(latency, 2),
        "faces_detected": len(results)
    }


@app.post("/enroll")
async def enroll(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):
    if not name.strip():
        raise HTTPException(status_code=400, detail="Name is required")

    images = []

    for file in files:
        contents = await file.read()
        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            images.append(frame)
        except Exception:
            continue

    try:
        return service.enroll_person(name.strip(), images)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/process-video")
async def process_video(file: UploadFile = File(...)):
    video_id = str(uuid4())
    input_path = VIDEO_DIR / f"{video_id}_input.mp4"
    output_path = VIDEO_DIR / f"{video_id}_output.mp4"

    input_path.write_bytes(await file.read())

    capture = cv2.VideoCapture(str(input_path))

    if not capture.isOpened():
        raise HTTPException(status_code=400, detail="Could not open video")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_number = 0
    last_results = []

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        frame_number += 1

        if frame_number % 3 == 1:
            last_results = service.recognize_frame(frame)

        for result in last_results:
            box = result["box"]
            x, y = box["x"], box["y"]
            w, h = box["width"], box["height"]
            label = result["name"]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame, label, (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

        writer.write(frame)

    capture.release()
    writer.release()

    input_path.unlink(missing_ok=True)

    return {
        "video_id": video_id,
        "video_url": f"/videos/{video_id}",
        "message": "Video processed successfully"
    }


@app.get("/videos/{video_id}")
def get_video(video_id: str):
    path = VIDEO_DIR / f"{video_id}_output.mp4"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(path, media_type="video/mp4")
