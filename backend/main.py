from fastapi import FastAPI, Response, BackgroundTasks, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn
import sys
import os
import threading
import shutil
import uuid

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import attendance
import final_software_opencv as final
from backend.camera import VideoCamera

print("Starting main.py...")
app = FastAPI()
print("FastAPI app created.")

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

camera = VideoCamera()

@app.get("/")
def read_root():
    return {"status": "running"}

@app.get("/video_feed")
def video_feed():
    def gen(cam):
        while True:
            frame = cam.get_frame()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
            else:
                break
    return StreamingResponse(gen(camera), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/attendance")
def get_attendance():
    return {"marked": attendance.get_marked()}

from backend import auth
from pydantic import BaseModel

app.include_router(auth.router, prefix="/auth", tags=["auth"])

class DatasetStartRequest(BaseModel):
    username: str
    branch: str
    dept: str = ""
    year: str

def _dataset_root_for(branch, dept, year):
    output_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output'))
    parts = [output_root, branch]
    if dept:
        parts.append(dept)
    parts.append(year)
    return os.path.join(*parts)

@app.post("/dataset/start")
def start_dataset(req: DatasetStartRequest):
    camera.start_dataset_capture(req.username, req.branch, req.dept, req.year)
    return {"status": "started", "user": req.username, "path": camera.dataset_output_folder}

@app.post("/dataset/import")
async def import_dataset_images(
    username: str = Form(...),
    branch: str = Form(...),
    year: str = Form(...),
    dept: str = Form(""),
    files: list[UploadFile] = File(...)
):
    tmp_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'captures', 'imports', str(uuid.uuid4())))
    os.makedirs(tmp_root, exist_ok=True)
    saved_paths = []

    try:
        for upload in files:
            filename = os.path.basename(upload.filename or "")
            if not filename:
                continue
            path = os.path.join(tmp_root, filename)
            with open(path, "wb") as f:
                f.write(await upload.read())
            saved_paths.append(path)

        output_root = _dataset_root_for(branch, dept, year)
        result = final.import_images_to_dataset(output_root, username, saved_paths, crop_faces=True)
        result["status"] = "imported"
        result["user"] = username
        return result
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

@app.post("/stop")
def stop_mode():
    camera.stop_mode()
    return {"status": "stopped"}

from backend.training import TrainingService

training_service = TrainingService()

@app.post("/train")
def train_model(background_tasks: BackgroundTasks):
    started = training_service.start_training(background_tasks)
    if started:
        return {"status": "started"}
    else:
        return {"status": "already_running"}

@app.get("/train/status")
def get_training_status():
    return training_service.get_status()

@app.post("/recognition/start")
def start_recognition():
    camera.start_recognition()
    return {"status": "recognition_started"}

@app.post("/mark")
def mark_attendance():
    marked = camera.mark_current_attendance()
    return {"status": "marked", "names": marked}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
