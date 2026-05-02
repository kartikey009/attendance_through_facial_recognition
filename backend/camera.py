import cv2
import threading
import sys
import os
import numpy as np
import pickle
import time

# Add parent directory to path to import existing modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import face_detect
import attendance
import final_software_opencv as final

class VideoCamera(object):
    def __init__(self):
        self.video = None
        
        self.mode = "idle" # idle, dataset, recognition
        self.dataset_params = {}
        self.recog_params = {}
        
        # Dataset state
        self.dataset_saved_count = 0
        self.dataset_target_count = 0
        self.dataset_output_folder = ""
        self.dataset_name = ""
        
        # Recognition state
        self.classifier_path = "classifier_buffalo.pkl"
        self.embeddings_dict = {}
        self.threshold = 0.90 # Strict threshold from final_software_opencv
        self.names = []
        self.emb_matrix = None
        self.current_recognized = []
        
        self.lock = threading.Lock()

    def __del__(self):
        if self.video and self.video.isOpened():
            self.video.release()

    def _start_camera(self):
        if self.video is None or not self.video.isOpened():
            self.video = cv2.VideoCapture(0)
            self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Warmup
            time.sleep(0.5)

    def _stop_camera(self):
        if self.video and self.video.isOpened():
            self.video.release()
        self.video = None

    def start_dataset_capture(self, username, branch, dept, year):
        with self.lock:
            self._start_camera()
            self.mode = "dataset"
            self.dataset_name = username
            self.dataset_saved_count = 0
            self.dataset_target_count = final.DEFAULT_SAVE_BURST
            
            # Setup folder structure: output/{Branch}/{Dept}/{Year}/{Name}
            # If dept is empty (e.g. BCA), skip it: output/{Branch}/{Year}/{Name}
            output_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output'))
            
            parts = [output_root, branch]
            if dept:
                parts.append(dept)
            parts.append(year)
            parts.append(username.replace(" ", "_"))
            
            self.dataset_output_folder = os.path.join(*parts)
            os.makedirs(self.dataset_output_folder, exist_ok=True)
            
            # Count existing
            existing = [f for f in os.listdir(self.dataset_output_folder) if f.lower().endswith(('.png', '.jpg'))]
            self.dataset_start_index = len(existing)
            print(f"Starting dataset capture for {username} in {self.dataset_output_folder}")

    def stop_mode(self):
        with self.lock:
            self.mode = "idle"
            self.current_recognized = []
            self._stop_camera()

    def load_classifier(self):
        # Try to find classifier
        candidates = [
            self.classifier_path,
            os.path.join(os.path.dirname(__file__), '..', self.classifier_path),
            os.path.join(os.path.dirname(__file__), '..', 'output', self.classifier_path)
        ]
        path = None
        for c in candidates:
            if os.path.exists(c):
                path = c
                break
        
        if path:
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    self.embeddings_dict = data.get('embeddings', {})
                    self.threshold = data.get('threshold', 0.90)
                    self.names = list(self.embeddings_dict.keys())
                    if self.names:
                        self.emb_matrix = np.vstack([self.embeddings_dict[n] for n in self.names]).astype(np.float32)
                    print(f"Loaded classifier from {path} with {len(self.names)} classes")
                    return True
            except Exception as e:
                print(f"Error loading classifier: {e}")
                return False
        return False

    def start_recognition(self):
        if self.load_classifier():
            with self.lock:
                self._start_camera()
                self.mode = "recognition"
        else:
            print("Could not load classifier")

    def get_frame(self):
        with self.lock:
            mode = self.mode
            vid = self.video
            
        if mode == "idle" or vid is None or not vid.isOpened():
            # Return black frame with "Camera Off"
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera Off", (240, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()

        try:
            success, frame = vid.read()
        except Exception:
            success = False
            
        if not success:
            # Failed to read, maybe camera disconnected or released
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera Error/Stopped", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()

        if mode == "dataset":
            frame = self._process_dataset(frame)
        elif mode == "recognition":
            frame = self._process_recognition(frame)
            
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

    def _process_dataset(self, frame):
        if self.dataset_saved_count >= self.dataset_target_count:
            cv2.putText(frame, "Capture Complete!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            return frame

        boxes = face_detect.detect_faces(frame, conf_threshold=0.80)
        if boxes:
            # Sort by size
            boxes_sorted = sorted(boxes, key=lambda b: final._parse_box(b)[2]*final._parse_box(b)[3], reverse=True)
            x, y, w, h, _ = final._parse_box(boxes_sorted[0])
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Save face
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
            
            if x2 > x1 and y2 > y1:
                face = frame[y1:y2, x1:x2]
                idx = self.dataset_start_index + self.dataset_saved_count + 1
                fname = os.path.join(self.dataset_output_folder, f"{self.dataset_name}_{str(idx).zfill(4)}.png")
                try:
                    cv2.imwrite(fname, face)
                    self.dataset_saved_count += 1
                except Exception as e:
                    print(f"Error saving frame: {e}")

        cv2.putText(frame, f"Saved: {self.dataset_saved_count}/{self.dataset_target_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame

    def _process_recognition(self, frame):
        if self.emb_matrix is None:
            cv2.putText(frame, "No Classifier Loaded", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame

        boxes = face_detect.detect_faces(frame, conf_threshold=0.6)
        current_rec = []
        
        for b in boxes:
            x, y, w, h, _ = final._parse_box(b)
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            face = frame[y1:y2, x1:x2]
            emb = face_detect.get_embedding(face)
            
            label_text = "Unknown"
            color = (0, 0, 255)
            
            if emb is not None:
                emb = emb / (np.linalg.norm(emb) + 1e-6)
                sims = self.emb_matrix @ emb
                
                best_idx = np.argmax(sims)
                best_sim = float(sims[best_idx])
                
                # Top 2 check
                sorted_idx = np.argsort(sims)[::-1]
                second_idx = sorted_idx[1] if len(sorted_idx) > 1 else None
                second_sim = float(sims[second_idx]) if second_idx is not None else -1
                
                if best_sim >= self.threshold and (best_sim - second_sim) >= final.TOP2_MARGIN:
                    name = self.names[best_idx]
                    label_text = f"{name} ({best_sim:.2f})"
                    color = (0, 255, 0)
                    current_rec.append(name)
                    
                    # Auto mark? The original code was manual mark, but for web maybe we want auto or manual.
                    # Let's stick to manual mark via button for now, or just display.
                    # But the user might expect auto-marking. 
                    # The desktop app had a "Mark Present" button. I'll expose a "Mark" API.
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        with self.lock:
            self.current_recognized = list(set(current_rec))
            
        return frame

    def mark_current_attendance(self):
        marked = []
        with self.lock:
            to_mark = self.current_recognized
        
        for name in to_mark:
            if attendance.mark_present(name):
                marked.append(name)
        return marked
