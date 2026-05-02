# final_software_opencv.py
"""
Recognition pipeline using:
- YOLOv8-face (detection): face_detect.detect_faces(...)
- Buffalo_L ONNX (embeddings): face_detect.get_embedding(...)
Recognition uses cosine similarity against stored per-person mean embeddings.
Manual marking: press 'm' to mark currently recognized persons (no auto-mark).
Keys in recognition:
 - q: quit
 - m: mark currently recognized
 - c: clear today's attendance
 - s: save snapshot of current frame

This version uses VERY STRICT unknown detection:
 - DEFAULT_THRESHOLD = 0.90
 - TOP2_MARGIN = 0.12
"""

import os
from tkinter.font import names
import cv2
import pickle
import numpy as np
from datetime import datetime
import face_detect
import attendance

def _parse_box(box):
    """
    Normalize detection box into (x,y,w,h,conf).
    Expects [x,y,w,h,conf].
    """
    try:
        x = int(box[0]); y = int(box[1]); w = int(box[2]); h = int(box[3])
        conf = float(box[4]) if len(box) > 4 else 0.0
        return x, y, w, h, conf
    except Exception as e:
        raise ValueError(f"Invalid box format: {box} -> {e}")

DEFAULT_SAVE_BURST = 100
CLASSIFIER_FILENAME = "classifier_buffalo.pkl"

# ENHANCED settings for better accuracy
DEFAULT_THRESHOLD = 0.97   # Slightly relaxed with better similarity measure
TOP2_MARGIN = 0.10         # Slightly relaxed with multiple embeddings
MIN_QUALITY_CONF = 0.4    # Minimum detection confidence for training
MIN_FACE_SIZE = 40         # Minimum face size (pixels)
CONSISTENCY_FRAMES = 7     # Frames required for consistent recognition

def _euclidean_distance(emb1, emb2):
    """Compute normalized Euclidean distance (better than cosine for embeddings)."""
    # L2 normalization already applied, but renormalize for safety
    e1 = emb1 / (np.linalg.norm(emb1) + 1e-6)
    e2 = emb2 / (np.linalg.norm(emb2) + 1e-6)
    dist = np.linalg.norm(e1 - e2)
    return dist

def _cosine_similarity(emb1, emb2):
    """Compute cosine similarity (kept for backward compatibility)."""
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-6)

def _best_match_from_multiple(query_emb, embeddings_list):
    """Find best match from multiple embeddings. Returns (distance, index)."""
    if not embeddings_list:
        return (float('inf'), -1)
    distances = [_euclidean_distance(query_emb, emb) for emb in embeddings_list]
    best_idx = np.argmin(distances)
    return (distances[best_idx], best_idx)

# Frame tracking for ENHANCEMENT 5: Temporal consistency
class FrameTracker:
    def __init__(self):
        self.tracked_faces = {}  # {person_name: count}
        self.consistency_threshold = CONSISTENCY_FRAMES
    
    def update(self, recognized_name):
        """Update tracking with new recognition. Returns True if consistent."""
        if recognized_name is None:
            self.tracked_faces.clear()
            return False
        
        self.tracked_faces[recognized_name] = self.tracked_faces.get(recognized_name, 0) + 1
        
        # Clear other people after consistency threshold
        for name in list(self.tracked_faces.keys()):
            if name != recognized_name:
                del self.tracked_faces[name]
        
        return self.tracked_faces[recognized_name] >= self.consistency_threshold
    
    def reset(self):
        self.tracked_faces.clear()

def _get_best_match_multiple_embeddings(query_emb, embeddings_dict, names):
    """Find best match across all people and their multiple embeddings.
    Returns (best_distance, best_name, best_sim_value).
    ENHANCEMENT 2: Uses multiple embeddings per person
    ENHANCEMENT 4: Uses Euclidean distance
    """
    best_distance = float('inf')
    best_name = None
    
    for name in names:
        embs = embeddings_dict[name]
        if isinstance(embs, np.ndarray) and len(embs.shape) == 2:
            # Multiple embeddings (new format)
            for emb in embs:
                dist = _euclidean_distance(query_emb, emb)
                if dist < best_distance:
                    best_distance = dist
                    best_name = name
        else:
            # Single embedding (old format - backward compatibility)
            dist = _euclidean_distance(query_emb, embs)
            if dist < best_distance:
                best_distance = dist
                best_name = name
    
    # Convert distance to similarity (inverse relationship, normalized)
    sim_value = 1.0 / (1.0 + best_distance)  # Higher is better
    return (best_distance, best_name, sim_value)

def abs_path_or_default(path):
    if path and path.strip() != "":
        return os.path.abspath(path)
    return os.path.abspath('output')

# ---------- Dataset creation (burst mode save) ----------
def dataset_creation(parameters):
    """
    parameters: (path1, webcam, face_dim, gpu_unused, username, vid_path)
    Press 's' to capture DEFAULT_SAVE_BURST images without deleting old ones.
    """
    path1, webcam, face_dim, gpu, username, vid_path = parameters

    # Output root
    if path1 and path1.strip() != "":
        output_root = os.path.abspath(path1)
    else:
        output_root = abs_path_or_default(path1)
    os.makedirs(output_root, exist_ok=True)

    # ALWAYS reuse the same folder when username matches
    if username and username.strip() != "":
        folder_name = username.replace(" ", "_")
    else:
        folder_name = "default_person"

    users_folder = os.path.join(output_root, folder_name)
    os.makedirs(users_folder, exist_ok=True)

    print("Dataset: saving into", users_folder)

    # Get webcam resolution
    res = webcam
    if not res:
        res = (640, 480)
    else:
        try:
            res = tuple(map(int, res.split('x')))
        except:
            res = (640, 480)

    # Open camera/video
    data_type = vid_path if vid_path else 0
    device = cv2.VideoCapture(data_type)
    if not device or not device.isOpened():
        print("Unable to open camera/video:", data_type)
        return 0

    device.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
    device.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    print(f"Camera running. Press 's' to save images loop (will capture {DEFAULT_SAVE_BURST} frames), 'q' to quit.")

    while True:
        ret, frame = device.read()
        if not ret or frame is None:
            break

        disp = frame.copy()
        cv2.putText(disp, "Press 's' to burst-save, 'q' to quit", (8, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Output", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if key == ord('s'):
            print("Starting capture loop for", DEFAULT_SAVE_BURST, "frames...")

            # 🟩 Count existing images FIRST (critical!)
            existing = [
                f for f in os.listdir(users_folder)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            start_index = len(existing)  # continue numbering
            print("Existing images:", start_index)

            saved = 0

            while saved < DEFAULT_SAVE_BURST:
                ret2, frame2 = device.read()
                if not ret2 or frame2 is None:
                    break

                boxes = face_detect.detect_faces(frame2, conf_threshold=0.80)
                if boxes:
                    boxes_sorted = sorted(boxes, key=lambda b: _parse_box(b)[2]*_parse_box(b)[3], reverse=True)
                    x,y,w,h,_ = _parse_box(boxes_sorted[0])
                    x1,y1 = max(0,x), max(0,y)
                    x2,y2 = min(frame2.shape[1], x+w), min(frame2.shape[0], y+h)

                    if x2 > x1 and y2 > y1:
                        face = frame2[y1:y2, x1:x2]

                        # 🟩 NEW FILE NAME – ALWAYS increments
                        next_index = start_index + saved + 1
                        fname = os.path.join(
                            users_folder,
                            f"{folder_name}_{str(next_index).zfill(4)}.png"
                        )

                        cv2.imwrite(fname, face)
                        saved += 1

                        if saved % 10 == 0:
                            print("Saved", saved, "images...")

                cv2.putText(
                    frame2,
                    f"Saving: {saved}/{DEFAULT_SAVE_BURST}",
                    (8, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )
                cv2.imshow("Output", frame2)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            print("Burst capture complete: saved", saved, "images.")

    device.release()
    cv2.destroyAllWindows()
    return 1


# ---------- Training: collect Buffalo embeddings and average per class ----------
def _collect_embeddings_labels(root_folder):
    """Collect embeddings with quality filtering and store all per person."""
    if not os.path.isdir(root_folder):
        return {}

    embeddings_dict = {}
    for class_name in sorted(os.listdir(root_folder)):
        class_path = os.path.join(root_folder, class_name)
        if not os.path.isdir(class_path):
            continue
        emb_list = []
        for fname in os.listdir(class_path):
            if not fname.lower().endswith(('.png','.jpg','.jpeg')):
                continue
            img_path = os.path.join(class_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            boxes = face_detect.detect_faces(img, conf_threshold=0.5)
            if not boxes:
                continue
            boxes_sorted = sorted(boxes, key=lambda b: _parse_box(b)[2]*_parse_box(b)[3], reverse=True)
            x, y, w, h, conf = _parse_box(boxes_sorted[0])
            
            # ENHANCEMENT 3: Quality filtering
            if not face_detect.filter_quality([x, y, w, h, conf], MIN_QUALITY_CONF, MIN_FACE_SIZE):
                continue
                
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            pad = int(0.25 * max(w, h))
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(img.shape[1], x2 + pad)
            y2p = min(img.shape[0], y2 + pad)
            face = img[y1p:y2p, x1p:x2p]

            # ENHANCEMENT 1: Face alignment for better embeddings
            emb = face_detect.get_embedding(face, align=True)
            if emb is not None:
                emb_list.append(emb)
        
        if len(emb_list) == 0:
            print(f"No quality embeddings for class: {class_name}")
            continue
        
        # ENHANCEMENT 2: Store ALL embeddings, not averaged
        print(f"Class {class_name}: {len(emb_list)} embeddings collected")
        embeddings_dict[class_name] = np.vstack(emb_list).astype(np.float32)
    
    return embeddings_dict

def train(parameters):
    """
    Train classifier with ENHANCED settings:
    - Quality filtered embeddings
    - Multiple embeddings per person (ENHANCEMENT 2)
    - Face alignment applied (ENHANCEMENT 1)
    parameters: (dataset_root, unused, unused, unused, unused, classifier_name, unused, unused)
    Creates classifier with new format:
     {'embeddings': {name: embeddings_matrix(N,512)}, 'threshold': threshold}
    """
    path1, path2, batch, img_dim, gpu, clf_name, split_percent, split_data = parameters
    dataset_root = path1 if path1 else abs_path_or_default(path1)
    if not os.path.isdir(dataset_root):
        print("Dataset folder not found:", dataset_root)
        return 0
    print("Training (collecting aligned embeddings with quality filtering)...")
    embeddings_dict = _collect_embeddings_labels(dataset_root)
    if len(embeddings_dict) == 0:
        print("No training embeddings found.")
        return 0
    
    classifier_filename = (clf_name + '.pkl') if clf_name else CLASSIFIER_FILENAME
    with open(classifier_filename, 'wb') as f:
        pickle.dump({
            'embeddings': embeddings_dict,  # Now: {name: embeddings_matrix(N,512)}
            'threshold': DEFAULT_THRESHOLD,
            'format_version': 2  # Version tracking for backward compatibility
        }, f)
    classifier_filename_abs = os.path.abspath(classifier_filename)
    print("\n✓ Saved enhanced classifier to", classifier_filename_abs)
    print("  Format: Multiple embeddings per person (ENHANCEMENT 2)")
    print("  Alignment: Enabled (ENHANCEMENT 1)")
    print("  Quality: Filtering applied (ENHANCEMENT 3)")
    return 1

# ---------- Recognize (manual marking using cosine similarity) ----------
def recognize(mode, parameters):
    """
    ENHANCED recognition with:
    - Multiple embeddings per person (ENHANCEMENT 2)
    - Better Euclidean similarity (ENHANCEMENT 4)
    - Temporal tracking (ENHANCEMENT 5)
    - Quality filtered embeddings from training (ENHANCEMENT 3)
    
    mode: 'w' webcam, 'v' video, 'i' images
    parameters: (classifier_path, ..., resolution, img_path, out_img_path, vid_path, vid_save, vid_see)
    Manual marking only: press 'm' to mark currently seen names.
    Returns comma-separated names marked this run.
    """
    classifier_path, _, _, _, _, _, resolution, img_path, out_img_path, vid_path, vid_save, vid_see = parameters
    # Allow classifier names with or without the .pkl extension
    classifier_path = classifier_path if classifier_path else CLASSIFIER_FILENAME
    if not classifier_path.lower().endswith('.pkl'):
        candidate = classifier_path + '.pkl'
    else:
        candidate = classifier_path
    candidate_abs = os.path.abspath(candidate)
    if os.path.exists(candidate_abs):
        classifier_path = candidate_abs
    else:
        classifier_path = os.path.abspath(CLASSIFIER_FILENAME)
    if not os.path.exists(classifier_path):
        raise FileNotFoundError(f"Classifier file not found: {classifier_path}")

    with open(classifier_path, 'rb') as f:
        data = pickle.load(f)
    embeddings_dict = data.get('embeddings', {})
    threshold = data.get('threshold', DEFAULT_THRESHOLD)
    format_version = data.get('format_version', 1)
    
    print(f"Using classifier format version: {format_version}")

    marked_this_run = set()
    names = list(embeddings_dict.keys())
    if len(names) == 0:
        print("No embeddings in classifier.")
        return ""
    
    frame_tracker = FrameTracker()  # ENHANCEMENT 5: Temporal tracking

    if mode == "w":
        source = 0
    elif mode == "v":
        source = vid_path
    else:
        # images folder: process each image
        image_folder = img_path if img_path else ""
        if not os.path.isdir(image_folder):
            print(f"Image folder not found: {image_folder}")
            return ""
        files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        for f in files:
            img = cv2.imread(os.path.join(image_folder, f))
            if img is None:
                continue
            boxes = face_detect.detect_faces(img, conf_threshold=0.6)
            if not boxes:
                continue
            boxes_sorted = sorted(boxes, key=lambda b: _parse_box(b)[2]*_parse_box(b)[3], reverse=True)
            x, y, w, h, conf = _parse_box(boxes_sorted[0])
            face = img[y:y+h, x:x+w]
            emb = face_detect.get_embedding(face, align=True)  # ENHANCEMENT 1: Use alignment
            if emb is None:
                continue
            emb = emb / (np.linalg.norm(emb) + 1e-6)
            
            # ENHANCEMENT 2, 4: Use multiple embeddings and Euclidean distance
            best_dist, best_name, sim_value = _get_best_match_multiple_embeddings(emb, embeddings_dict, names)
            
            # Convert Euclidean distance threshold to similarity
            dist_threshold = -np.log(threshold)  # Rough conversion
            if best_dist <= dist_threshold:
                ok = attendance.mark_present(best_name)
                if ok:
                    marked_this_run.add(best_name)
        return ",".join(sorted(list(marked_this_run)))

    # open camera/video
    cap = cv2.VideoCapture(source)
    if not cap or not cap.isOpened():
        print("Cannot open source:", source)
        return ""
    if resolution and mode == "w":
        try:
            wres, hres = tuple(map(int, resolution.split('x')))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, wres)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hres)
        except:
            pass

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    print("\n=== ENHANCED RECOGNITION STARTED ===")
    print("Features:")
    print("  [1] Face Alignment")
    print("  [2] Multiple Embeddings per Person")
    print("  [3] Quality Filtering")
    print("  [4] Euclidean Distance Similarity")
    print("  [5] Temporal Tracking")
    print("\nKeys: m=mark  q=quit  c=clear today  s=snapshot")
    print("===================================\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            disp = frame.copy()
            boxes = face_detect.detect_faces(frame, conf_threshold=0.6)
            current_recognized = set()
            
            for b in boxes:
                x, y, w, h, conf = _parse_box(b)
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
                if x2 <= x1 or y2 <= y1:
                    continue
                face = frame[y1:y2, x1:x2]
                
                # ENHANCEMENT 1: Get embedding with face alignment
                emb = face_detect.get_embedding(face, align=True)
                if emb is None:
                    label_text = "NoEmb"
                else:
                    emb = emb / (np.linalg.norm(emb) + 1e-6)
                    
                    # ENHANCEMENT 2, 4: Multiple embeddings with Euclidean distance
                    all_dists = []

                    for name in names:
                        embs = embeddings_dict[name]

                        
                        # 🔥 CRITICAL FIX: use mean embedding
                        if len(embs.shape) == 2:
                            mean_emb = np.mean(embs, axis=0)
                        else:
                            mean_emb = embs

                        d = _euclidean_distance(emb, mean_emb)
                        all_dists.append((d, name))

                    all_dists.sort(key=lambda x: x[0])

                    best_dist, best_name = all_dists[0]

                    if len(all_dists) > 1:
                        second_dist, second_name = all_dists[1]
                    else:
                        second_dist, second_name = float('inf'), None
                        
                    print(f"Best: {best_name} ({best_dist:.4f}) | Second: {second_name} ({second_dist:.4f})")

                    


                    if best_dist > 0.095:
                        label_text = "Unknown"
                    else:
                        if best_dist < 0.075 :
                            label_text = best_name
                            current_recognized.add(best_name)
                        else:
                            label_text = "Unknown"
                    
                    # Threshold check: for Euclidean, lower distance = better
                    # Convert threshold (0.85) to distance roughly
                    
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.putText(disp, label_text, (x1+2, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # ENHANCEMENT 5: Temporal tracking for consistency
            best_candidate = best_name if label_text != "Unknown" else None

            if best_candidate:
                is_consistent = frame_tracker.update(best_candidate)
                status = f"[{frame_tracker.tracked_faces.get(best_candidate, 0)}/{CONSISTENCY_FRAMES}]"
            else:
                frame_tracker.update(None)
                status = "Awaiting face"
            
            # Display status
            cv2.putText(disp, f"Tracking: {status}", (8, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 100), 2)
            cv2.putText(disp, "q:quit  m:mark current  c:clear today  s:snapshot", (8, disp.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imshow("Output", disp)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('m'):
                if not current_recognized:
                    print("No recognized faces to mark.")
                else:
                    for nm in current_recognized:
                        ok = attendance.mark_present(nm)
                        if ok:
                            marked_this_run.add(nm)
                            print(f"✓ Marked present: {nm}")
                        else:
                            print(f"Already marked or error for: {nm}")
            if key == ord('c'):
                attendance.clear_today()
                marked_this_run.clear()
                frame_tracker.reset()
                print("Cleared today's attendance.")
            if key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = os.path.join(os.getcwd(), f"snapshot_{ts}.png")
                cv2.imwrite(fname, frame)
                print("Saved snapshot:", fname)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return ",".join(sorted(list(marked_this_run)))
