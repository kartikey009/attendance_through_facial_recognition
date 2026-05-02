# face_detect.py
"""
YOLOv8-face detector + Buffalo_L ONNX embedding extractor.

Functions:
- detect_faces(image, conf_threshold=0.60) -> list of [x,y,w,h,conf]
- get_embedding(face_image) -> 1D numpy float32 L2-normalized vector

Model locations (edit paths if needed):
- YOLOv8: models/yolov8_face/best.pt
- Buffalo ONNX: models/buffalo_l/*.onnx  (first .onnx will be used)

Requires: ultralytics, onnxruntime, opencv-python, numpy
"""
import os
import glob
import numpy as np
import cv2
import math

# Try to import ultralytics YOLO and onnxruntime
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except Exception:
    YOLO = None
    _YOLO_AVAILABLE = False

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except Exception:
    ort = None
    _ORT_AVAILABLE = False

# Default model paths - adjust to your project layout if needed
YOLO_MODEL_PATH = os.path.join(os.getcwd(), "models", "yolov8_face", "best.pt")
BUFFALO_FOLDER = os.path.join(os.getcwd(), "models", "buffalo_l")
print("Current working dir:", os.getcwd())
print("Buffalo folder:", BUFFALO_FOLDER)
# Globals to hold loaded models
_yolo_model = None
_ort_session = None
_ort_input_shape = None
_landmark_session = None  # For face alignment (2d106det.onnx)

def _load_yolo():
    global _yolo_model
    if _yolo_model is not None:
        return True
    if not _YOLO_AVAILABLE:
        print("Detect error: YOLO (ultralytics) not available. Install: pip install ultralytics")
        return False
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"Detect error: YOLO weights not found at {YOLO_MODEL_PATH}")
        return False
    try:
        _yolo_model = YOLO(YOLO_MODEL_PATH)
        print("YOLO loaded:", YOLO_MODEL_PATH)
        return True
    except Exception as e:
        print("YOLO load error:", e)
        _yolo_model = None
        return False

def _load_buffalo_onnx():
    """Load embedding model (w600k_r50.onnx)"""
    global _ort_session, _ort_input_shape
    if _ort_session is not None:
        return True
    if not _ORT_AVAILABLE:
        print("Detect error: onnxruntime not available. Install: pip install onnxruntime")
        return False
    if not os.path.isdir(BUFFALO_FOLDER):
        print(f"Buffalo folder not found: {BUFFALO_FOLDER}")
        return False
    # Use w600k_r50.onnx for embeddings
    onnx_path = os.path.join(BUFFALO_FOLDER, "w600k_r50.onnx")
    print("Trying to load:", onnx_path)
    print("Exists:", os.path.exists(onnx_path))
    if not os.path.exists(onnx_path):
        print(f"Embedding model not found: {onnx_path}")
        return False
    try:
        providers = ['CPUExecutionProvider']
        _ort_session = ort.InferenceSession(onnx_path, providers=providers)
        inp = _ort_session.get_inputs()[0].shape  # e.g. (1,3,112,112)
        _ort_input_shape = tuple(inp)
        print("✅ Buffalo embedding model loaded:", onnx_path)
        return True
    except Exception as e:
        print("Buffalo ONNX load error:", e)
        _ort_session = None
        _ort_input_shape = None
        return False

def _load_landmark_detector():
    """Load 106-point landmark detector (2d106det.onnx) for face alignment."""
    global _landmark_session
    if _landmark_session is not None:
        return True
    if not _ORT_AVAILABLE:
        return False
    landmark_path = os.path.join(BUFFALO_FOLDER, "2d106det.onnx")
    if not os.path.exists(landmark_path):
        return False
    try:
        providers = ['CPUExecutionProvider']
        _landmark_session = ort.InferenceSession(landmark_path, providers=providers)
        print("Landmark detector loaded:", landmark_path)
        return True
    except Exception:
        _landmark_session = None
        return False

def detect_faces(image, conf_threshold=0.60):
    """
    Detect faces and return list of boxes [x,y,w,h,conf].
    Uses ultralytics YOLO if available and model path exists.
    """
    if not _load_yolo():
        # fallback: simple OpenCV Haar cascade (very weak)
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                face_cascade = cv2.CascadeClassifier(cascade_path)
                rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                return [[int(x),int(y),int(w),int(h), 0.0] for (x,y,w,h) in rects]
        except Exception:
            pass
        return []

    # Run inference
    try:
        results = _yolo_model(image)  # ultralytics returns Results object(s)
    except Exception as e:
        print("YOLO inference error:", e)
        return []

    boxes = []
    # take first (batch size 1)
    try:
        res = results[0]
        dets = res.boxes.data.cpu().numpy()
        for det in dets:
            # det format: x1,y1,x2,y2,conf,cls
            try:
                x1, y1, x2, y2, conf, cls = det
            except Exception:
                # less expected format: skip
                continue
            if conf < conf_threshold:
                continue
            x = int(max(0, round(x1)))
            y = int(max(0, round(y1)))
            w = int(max(1, round(x2 - x1)))
            h = int(max(1, round(y2 - y1)))
            boxes.append([x, y, w, h, float(conf)])
    except Exception:
        # structured access fallback
        try:
            for r in results:
                for box in r.boxes:
                    b = box.xyxy.cpu().numpy()[0]
                    conf = float(box.conf.cpu().numpy()[0])
                    if conf < conf_threshold:
                        continue
                    x1, y1, x2, y2 = b
                    x = int(max(0, round(x1)))
                    y = int(max(0, round(y1)))
                    w = int(max(1, round(x2 - x1)))
                    h = int(max(1, round(y2 - y1)))
                    boxes.append([x, y, w, h, conf])
        except Exception:
            pass
    return boxes

def _preprocess_for_onnx(face_img, target_shape):
    """Preprocess face image for embedding extraction."""
    if target_shape is None or len(target_shape) < 4:
        th, tw = 112, 112
    else:
        _, _, th, tw = target_shape
    img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (tw, th))
    arr = img.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # Normalize to [-1,1]
    arr = np.transpose(arr, (2, 0, 1)).astype(np.float32)  # HWC -> CHW
    arr = np.expand_dims(arr, 0)  # Add batch dimension
    return arr

def get_landmarks(face_image):
    """Detect 106 facial landmarks. Returns (106,2) array or None."""
    if not _load_landmark_detector():
        return None
    try:
        img = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (192, 192))  # Standard input size
        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        arr = np.transpose(arr, (2, 0, 1)).astype(np.float32)
        arr = np.expand_dims(arr, 0)
        input_name = _landmark_session.get_inputs()[0].name
        output_name = _landmark_session.get_outputs()[0].name
        result = _landmark_session.run([output_name], {input_name: arr})[0]
        landmarks = result.reshape(-1, 2)
        h, w = face_image.shape[:2]
        landmarks[:, 0] = landmarks[:, 0] * w / 192
        landmarks[:, 1] = landmarks[:, 1] * h / 192
        return landmarks
    except Exception:
        return None

def align_face(face_image, landmarks):
    """Align face to canonical position using landmarks. Returns aligned face."""
    if landmarks is None or len(landmarks) < 5:
        return face_image
    try:
        # Use eye landmarks for alignment
        left_eye = np.mean(landmarks[33:42], axis=0)  # Left eye area
        right_eye = np.mean(landmarks[42:48], axis=0)  # Right eye area
        target_size = 112
        src_points = np.array([left_eye, right_eye], dtype=np.float32)
        dst_points = np.array([
            [target_size * 0.3, target_size * 0.4],
            [target_size * 0.7, target_size * 0.4]
        ], dtype=np.float32)
        transform = cv2.getAffineTransform(src_points, dst_points)
        aligned = cv2.warpAffine(face_image, transform, (target_size, target_size),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return aligned
    except Exception:
        return face_image

def filter_quality(box, min_conf=0.8, min_size=64):
    """Check if face detection passes quality filter."""
    x, y, w, h, conf = box
    return conf >= min_conf and w >= min_size and h >= min_size

def _preprocess_for_onnx_old(face_img, target_shape):
    """DEPRECATED: kept for compatibility."""
    return _preprocess_for_onnx(face_img, target_shape)

def get_embedding(face_img, align=True, return_conf=False):
    """
    Compute Buffalo embedding for face image with optional alignment.
    Returns:
    - if return_conf=False: 1D L2-normalized embedding or None
    - if return_conf=True: (embedding, confidence) tuple
    """
    if not _load_buffalo_onnx():
        return None if not return_conf else (None, 0.0)

    try:
        # Apply face alignment if requested
        confidence = 1.0
        if align:
            landmarks = get_landmarks(face_img)
            if landmarks is not None:
                face_img = align_face(face_img, landmarks)
                confidence = 0.95  # Slight confidence boost for aligned faces

        inp_shape = _ort_input_shape
        if inp_shape is None:
            inp_shape = (1,3,112,112)
        arr = _preprocess_for_onnx(face_img, inp_shape)
        out_name = _ort_session.get_outputs()[0].name
        res = _ort_session.run([out_name], { _ort_session.get_inputs()[0].name: arr })[0]
        emb = np.array(res).reshape(-1).astype(np.float32)
        # L2 normalize
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        
        if return_conf:
            return (emb, confidence)
        return emb
    except Exception as e:
        print("Buffalo embedding error:", e)
        return (None, 0.0) if return_conf else None

print("🔄 Initializing models...")
_load_yolo()
_load_buffalo_onnx()
_load_landmark_detector()
# quick check at import
if __name__ == "__main__":
    
    print("face_detect.py loaded. YOLO available:", _YOLO_AVAILABLE, "onnxruntime available:", _ORT_AVAILABLE)
    print("YOLO model path:", YOLO_MODEL_PATH)
    print("Buffalo ONNX path:", BUFFALO_FOLDER)
