from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
from ultralytics import YOLO
import time
import os

app = FastAPI()

# Load YOLO model once
model = YOLO("best.pt")

# ✅ For testing now (your file in backend folder)
SOURCE = "Test.mp4"

# ✅ Later, replace above line with RTSP like:
# SOURCE = "rtsp://username:password@ip_address:554/stream"


def gen_frames():
    if not os.path.exists(SOURCE) and not SOURCE.startswith("rtsp"):
        raise RuntimeError(f"Video file not found: {SOURCE}")

    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open source (file/rtsp). Check path or RTSP URL.")

    while True:
        success, frame = cap.read()

        # If file ends, loop it for demo
        if not success:
            if not SOURCE.startswith("rtsp"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        results = model.predict(frame, conf=0.35, verbose=False)
        annotated = results[0].plot()

        ret, buffer = cv2.imencode(".jpg", annotated)
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    cap.release()


@app.get("/stream")
def stream():
    return StreamingResponse(gen_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/infer")
def infer():
    cap = cv2.VideoCapture(SOURCE)
    success, frame = cap.read()
    cap.release()

    if not success:
        return JSONResponse({"error": "Failed to read frame"}, status_code=500)

    results = model.predict(frame, conf=0.35, verbose=False)
    boxes = results[0].boxes

    helmet_count = 0
    no_helmet_count = 0

    if boxes is not None and boxes.cls is not None:
        for cls_id in boxes.cls.tolist():
            if int(cls_id) == 0:
                helmet_count += 1
            elif int(cls_id) == 1:
                no_helmet_count += 1

    return {
        "source": SOURCE,
        "helmet": helmet_count,
        "no_helmet": no_helmet_count,
        "timestamp": time.time()
    }