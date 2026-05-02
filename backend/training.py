import os
import cv2
import numpy as np
import pickle
import threading
import time
import sys

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import face_detect
import final_software_opencv as final

class TrainingService:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle" # idle, running, completed, error
        self.progress = 0
        self.message = ""
        self.error = None

    def get_status(self):
        with self.lock:
            return {
                "status": self.status,
                "progress": self.progress,
                "message": self.message,
                "error": str(self.error) if self.error else None
            }

    def start_training(self, background_tasks):
        with self.lock:
            if self.status == "running":
                return False
            self.status = "running"
            self.progress = 0
            self.message = "Starting..."
            self.error = None
        
        background_tasks.add_task(self._run_training)
        return True

    def _run_training(self):
        try:
            # Setup paths
            dataset_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output'))
            if not os.path.isdir(dataset_root):
                raise Exception(f"Dataset folder not found: {dataset_root}")

            # Step 1: Find all images using os.walk
            self._update(0, "Scanning dataset...")
            image_paths = [] # (class_name, full_path)
            
            for root, dirs, files in os.walk(dataset_root):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        # The class name is the folder name containing the image
                        class_name = os.path.basename(root)
                        full_path = os.path.join(root, file)
                        image_paths.append((class_name, full_path))
            
            total_images = len(image_paths)
            if total_images == 0:
                raise Exception("No training images found.")

            # Step 2: Process images
            embeddings_dict = {}
            processed_count = 0
            
            # Group by class for averaging later
            class_embeddings = {} # { class_name: [emb1, emb2...] }

            for class_name, img_path in image_paths:
                processed_count += 1
                percent = int((processed_count / total_images) * 90)
                # Show generic progress, not specific names
                self._update(percent, f"Processing images... ({processed_count}/{total_images})")

                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                face, _ = final._largest_face_crop_or_fallback(
                    img,
                    detect_confidence=0.5,
                    allow_fallback=True
                )
                if face is None:
                    continue
                
                # Embed
                emb = face_detect.get_embedding(face)
                if emb is not None:
                    if class_name not in class_embeddings:
                        class_embeddings[class_name] = []
                    class_embeddings[class_name].append(emb)

            # Step 3: Average and Save
            self._update(90, "Finalizing model...")
            for class_name, emb_list in class_embeddings.items():
                if not emb_list:
                    continue
                mean_emb = np.mean(np.vstack(emb_list), axis=0)
                mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-6)
                embeddings_dict[class_name] = mean_emb

            if not embeddings_dict:
                raise Exception("No valid face embeddings extracted.")

            # Save
            classifier_filename = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'classifier_buffalo.pkl'))
            with open(classifier_filename, 'wb') as f:
                pickle.dump({'embeddings': embeddings_dict, 'threshold': 0.90}, f)

            self._update(100, "Training completed successfully!")
            with self.lock:
                self.status = "completed"

        except Exception as e:
            print(f"Training error: {e}")
            with self.lock:
                self.status = "error"
                self.error = str(e)
                self.message = f"Error: {e}"

    def _update(self, progress, message):
        with self.lock:
            self.progress = progress
            self.message = message
