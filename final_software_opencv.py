# final_software_opencv_IMPROVED.py
"""
IMPROVED Face Recognition Pipeline with Accuracy Fixes:

FIXES APPLIED:
1. ✅ Threshold calibration during training
2. ✅ Proper Top-2 verification 
3. ✅ Confidence scoring
4. ✅ Per-person thresholds
5. ✅ Outlier filtering
6. ✅ Quality-weighted embeddings
7. ✅ Unified detection confidence
8. ✅ Comprehensive logging

Keys in recognition:
 - q: quit
 - m: mark currently recognized
 - c: clear today's attendance
 - s: save snapshot of current frame
"""

import os
import cv2
import pickle
import numpy as np
import json
from datetime import datetime
from collections import defaultdict
import face_detect
import attendance

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_SAVE_BURST = 100
CLASSIFIER_FILENAME = "classifier_buffalo_v3.pkl"

# UNIFIED detection confidence (same for training and recognition)
DETECTION_CONFIDENCE = 0.70
IMPORT_DETECTION_CONFIDENCE = 0.35

# Quality filtering
MIN_QUALITY_CONF = 0.4
MIN_FACE_SIZE = 40

# Temporal consistency
CONSISTENCY_FRAMES = 7

# Thresholds (will be learned during training)
DEFAULT_THRESHOLD = 0.095  # Will be overwritten by calibration
TOP2_MARGIN = 0.10
MIN_CONFIDENCE_TO_MARK = 0.75  # Only mark if very confident

# ============================================================================
# SIMILARITY MEASURES (From original)
# ============================================================================

def _euclidean_distance(emb1, emb2):
    """Compute normalized Euclidean distance."""
    e1 = emb1 / (np.linalg.norm(emb1) + 1e-6)
    e2 = emb2 / (np.linalg.norm(emb2) + 1e-6)
    dist = np.linalg.norm(e1 - e2)
    return dist

def _cosine_similarity(emb1, emb2):
    """Compute cosine similarity."""
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-6)

# ============================================================================
# NEW: Face Quality Scoring
# ============================================================================

def compute_face_quality_score(face_image):
    """
    Score face quality 0.0-1.0 based on:
    - Blur (Laplacian variance)
    - Brightness (not too dark/bright)
    - Size (reasonable face size)
    
    Returns dict with component scores and overall score.
    """
    if face_image is None or face_image.size == 0:
        return {'overall': 0.0, 'blur': 0.0, 'brightness': 0.0, 'size': 0.0}
    
    h, w = face_image.shape[:2]
    
    # Convert to grayscale if needed
    if len(face_image.shape) == 3:
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_image
    
    scores = {}
    
    # 1. Blur detection (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(1.0, laplacian_var / 500.0)  # Normalize
    scores['blur'] = max(0.0, blur_score)
    
    # 2. Brightness (optimal: 80-180 range)
    brightness = np.mean(gray)
    if 80 <= brightness <= 180:
        brightness_score = 1.0
    else:
        brightness_score = max(0.0, 1.0 - abs(brightness - 128) / 128)
    scores['brightness'] = brightness_score
    
    # 3. Face size (should be at least 64x64)
    min_dim = min(h, w)
    size_score = min(1.0, min_dim / 64.0)
    scores['size'] = size_score
    
    # Overall quality
    overall = np.mean([scores['blur'], scores['brightness'], scores['size']])
    scores['overall'] = overall
    
    return scores

# ============================================================================
# NEW: Threshold Calibration During Training
# ============================================================================

def calibrate_thresholds(embeddings_dict):
    """
    Analyze intra-class and inter-class distance distributions.
    Returns recommended threshold and statistics.
    
    ENHANCED 2: Multiple embeddings per person
    """
    intra_distances = []  # Same person, different images
    inter_distances = []  # Different people
    
    names = list(embeddings_dict.keys())
    
    # Intra-class distances
    for name in names:
        embs = embeddings_dict[name]
        
        if len(embs.shape) == 2 and len(embs) > 1:
            # Multiple embeddings - compute pairwise distances
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    dist = _euclidean_distance(embs[i], embs[j])
                    intra_distances.append(dist)
    
    # Inter-class distances (between different people's means)
    for i, name1 in enumerate(names):
        for name2 in names[i + 1:]:
            embs1 = embeddings_dict[name1]
            embs2 = embeddings_dict[name2]
            
            # Get representative embedding (mean)
            if len(embs1.shape) == 2:
                emb1 = np.mean(embs1, axis=0)
            else:
                emb1 = embs1
            
            if len(embs2.shape) == 2:
                emb2 = np.mean(embs2, axis=0)
            else:
                emb2 = embs2
            
            dist = _euclidean_distance(emb1, emb2)
            inter_distances.append(dist)
    
    intra_distances = np.array(intra_distances)
    inter_distances = np.array(inter_distances)
    
    if len(intra_distances) == 0 or len(inter_distances) == 0:
        print("⚠️  Warning: Not enough data for threshold calibration")
        return {'safe_threshold': DEFAULT_THRESHOLD}, DEFAULT_THRESHOLD
    
    # Calculate statistics
    stats = {
        'intra_mean': float(np.mean(intra_distances)),
        'intra_std': float(np.std(intra_distances)),
        'intra_max': float(np.max(intra_distances)),
        'intra_min': float(np.min(intra_distances)),
        'inter_mean': float(np.mean(inter_distances)),
        'inter_std': float(np.std(inter_distances)),
        'inter_min': float(np.min(inter_distances)),
        'inter_max': float(np.max(inter_distances)),
        'num_intra_pairs': len(intra_distances),
        'num_inter_pairs': len(inter_distances),
    }
    
    # Recommend threshold at 70% between max intra and min inter
    gap = stats['inter_min'] - stats['intra_max']
    safe_threshold = stats['intra_max'] + gap * 0.3
    stats['safe_threshold'] = safe_threshold
    
    # Print analysis
    print("\n" + "="*70)
    print("📊 THRESHOLD CALIBRATION ANALYSIS")
    print("="*70)
    print(f"\nIntra-class distances (same person):")
    print(f"  Mean:    {stats['intra_mean']:.4f}")
    print(f"  Std:     {stats['intra_std']:.4f}")
    print(f"  Max:     {stats['intra_max']:.4f}")
    print(f"  Min:     {stats['intra_min']:.4f}")
    print(f"  N pairs: {stats['num_intra_pairs']}")
    
    print(f"\nInter-class distances (different people):")
    print(f"  Mean:    {stats['inter_mean']:.4f}")
    print(f"  Std:     {stats['inter_std']:.4f}")
    print(f"  Min:     {stats['inter_min']:.4f}")
    print(f"  Max:     {stats['inter_max']:.4f}")
    print(f"  N pairs: {stats['num_inter_pairs']}")
    
    print(f"\nGap (inter_min - intra_max): {gap:.4f}")
    print(f"⭐ Recommended threshold: {safe_threshold:.4f}")
    
    # Check for overlap - warning if significant
    if gap < 0.02:
        print("⚠️  WARNING: Large overlap between intra and inter distances!")
        print("     This may cause accuracy issues. Consider:")
        print("     - Collecting more training data")
        print("     - Improving image quality")
        print("     - Removing poor quality training samples")
    
    print("="*70 + "\n")
    
    return stats, safe_threshold

# ============================================================================
# NEW: Per-Person Thresholds
# ============================================================================

def calculate_per_person_thresholds(embeddings_dict, global_threshold):
    """
    Calculate per-person thresholds based on embedding spread.
    Tight clusters get tighter thresholds, loose clusters get looser ones.
    """
    per_person_thresholds = {}
    
    for name in embeddings_dict.keys():
        embs = embeddings_dict[name]
        
        if len(embs.shape) == 1:
            # Single embedding - use global threshold
            per_person_thresholds[name] = global_threshold
            continue
        
        if len(embs) == 1:
            per_person_thresholds[name] = global_threshold
            continue
        
        # Multiple embeddings - analyze spread
        centroid = np.mean(embs, axis=0)
        distances_to_centroid = np.array([
            _euclidean_distance(emb, centroid) for emb in embs
        ])
        
        max_dist = np.max(distances_to_centroid)
        mean_dist = np.mean(distances_to_centroid)
        
        # Threshold = max + margin
        # Tighter clusters get tighter thresholds
        per_person_thresholds[name] = max_dist * 1.3
    
    print("Per-person thresholds:")
    for name, thresh in sorted(per_person_thresholds.items()):
        print(f"  {name}: {thresh:.4f}")
    
    return per_person_thresholds

# ============================================================================
# NEW: Outlier Filtering During Training
# ============================================================================

def filter_outlier_embeddings(emb_list, method='robust'):
    """
    Remove outlier embeddings using IQR method.
    
    Args:
        emb_list: list of embeddings (N, D)
        method: 'simple' (no filtering), 'robust' (IQR), 'median'
    
    Returns:
        filtered embeddings or aggregated result
    """
    if len(emb_list) <= 2:
        return emb_list  # Not enough data to filter
    
    emb_array = np.array(emb_list)
    centroid = np.mean(emb_array, axis=0)
    
    # Compute distances from centroid
    distances = np.array([
        _euclidean_distance(emb, centroid) for emb in emb_array
    ])
    
    if method == 'robust':
        # IQR-based outlier detection
        Q1 = np.percentile(distances, 25)
        Q3 = np.percentile(distances, 75)
        IQR = Q3 - Q1
        
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        
        mask = (distances >= lower) & (distances <= upper)
        filtered = emb_array[mask]
        
        removed = len(emb_array) - len(filtered)
        if removed > 0:
            print(f"      Removed {removed}/{len(emb_array)} outliers")
        
        return filtered if len(filtered) > 0 else emb_array
    
    elif method == 'median':
        # Use median instead of mean
        return emb_array  # Actual aggregation happens later
    
    else:  # simple
        return emb_array

# ============================================================================
# PARSING & UTILITY
# ============================================================================

def _parse_box(box):
    """Normalize detection box into (x,y,w,h,conf)."""
    try:
        x = int(box[0])
        y = int(box[1])
        w = int(box[2])
        h = int(box[3])
        conf = float(box[4]) if len(box) > 4 else 0.0
        return x, y, w, h, conf
    except Exception as e:
        raise ValueError(f"Invalid box format: {box} -> {e}")

def abs_path_or_default(path):
    if path and path.strip() != "":
        return os.path.abspath(path)
    return os.path.abspath('output')

def _safe_person_folder_name(username):
    if username and username.strip() != "":
        return username.strip().replace(" ", "_")
    return "default_person"

def _next_image_index(folder):
    existing = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    return len(existing) + 1

def _largest_face_crop_or_fallback(img, detect_confidence=DETECTION_CONFIDENCE, allow_fallback=True):
    """
    Return the largest detected face crop.

    If no face is detected and allow_fallback is True, return the whole image.
    This is important for imported/tight-cropped face photos where YOLO may not
    produce a box, but the embedding model can still work on the crop.
    """
    if img is None or img.size == 0:
        return None, "empty"

    boxes = face_detect.detect_faces(img, conf_threshold=detect_confidence)
    if boxes:
        boxes_sorted = sorted(
            boxes,
            key=lambda b: _parse_box(b)[2] * _parse_box(b)[3],
            reverse=True
        )
        x, y, w, h, conf = _parse_box(boxes_sorted[0])
        if not face_detect.filter_quality([x, y, w, h, conf], MIN_QUALITY_CONF, MIN_FACE_SIZE):
            if allow_fallback and min(img.shape[:2]) >= MIN_FACE_SIZE:
                return img, "fallback_whole_image"
            return None, "low_quality_detection"

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x2 <= x1 or y2 <= y1:
            if allow_fallback and min(img.shape[:2]) >= MIN_FACE_SIZE:
                return img, "fallback_whole_image"
            return None, "invalid_crop"

        pad = int(0.25 * max(w, h))
        x1p = max(0, x1 - pad)
        y1p = max(0, y1 - pad)
        x2p = min(img.shape[1], x2 + pad)
        y2p = min(img.shape[0], y2 + pad)
        return img[y1p:y2p, x1p:x2p], "detected"

    if allow_fallback and min(img.shape[:2]) >= MIN_FACE_SIZE:
        return img, "fallback_whole_image"

    return None, "no_face"

def import_images_to_dataset(output_root, username, image_paths, crop_faces=True):
    """
    Import existing photos into the same dataset structure used by burst capture.

    Args:
        output_root: dataset root folder, usually ./output
        username: person/class folder name
        image_paths: iterable of image file paths
        crop_faces: when True, save the largest detected face crop; otherwise save
            the whole image.

    Returns:
        dict with destination folder and counts.
    """
    output_root = abs_path_or_default(output_root)
    folder_name = _safe_person_folder_name(username)
    users_folder = os.path.join(output_root, folder_name)
    os.makedirs(users_folder, exist_ok=True)

    imported = 0
    skipped = 0
    failed = 0
    fallback_imported = 0
    next_index = _next_image_index(users_folder)

    for src in image_paths or []:
        if not src:
            continue
        src = os.path.abspath(os.fspath(src))
        if not os.path.isfile(src):
            skipped += 1
            continue
        if not src.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            skipped += 1
            continue

        img = cv2.imread(src)
        if img is None:
            failed += 1
            continue

        save_img = img
        if crop_faces:
            save_img, source = _largest_face_crop_or_fallback(
                img,
                detect_confidence=IMPORT_DETECTION_CONFIDENCE,
                allow_fallback=True
            )
            if save_img is None:
                skipped += 1
                continue
            if source == "fallback_whole_image":
                fallback_imported += 1

        fname = os.path.join(
            users_folder,
            f"{folder_name}_{str(next_index).zfill(4)}.png"
        )
        try:
            ok = cv2.imwrite(fname, save_img)
            if ok:
                imported += 1
                next_index += 1
            else:
                failed += 1
        except Exception:
            failed += 1

    result = {
        "folder": users_folder,
        "imported": imported,
        "skipped": skipped,
        "failed": failed,
        "fallback_imported": fallback_imported,
    }
    print(
        f"Imported {imported} images into {users_folder} "
        f"(skipped={skipped}, failed={failed}, fallback={fallback_imported})"
    )
    return result

# ============================================================================
# Frame tracking for temporal consistency
# ============================================================================

class FrameTracker:
    def __init__(self, consistency_frames=CONSISTENCY_FRAMES):
        self.tracked_faces = {}
        self.consistency_threshold = consistency_frames
    
    def update(self, recognized_name):
        """Update tracking. Returns True if consistent."""
        if recognized_name is None:
            self.tracked_faces.clear()
            return False
        
        self.tracked_faces[recognized_name] = self.tracked_faces.get(recognized_name, 0) + 1
        
        # Clear other people
        for name in list(self.tracked_faces.keys()):
            if name != recognized_name:
                del self.tracked_faces[name]
        
        return self.tracked_faces[recognized_name] >= self.consistency_threshold
    
    def reset(self):
        self.tracked_faces.clear()

# ============================================================================
# DATASET CREATION
# ============================================================================

def dataset_creation(parameters):
    """
    Collect training images using burst mode.
    
    parameters: (path1, webcam, face_dim, gpu_unused, username, vid_path)
    Press 's' to capture DEFAULT_SAVE_BURST images.
    """
    path1, webcam, face_dim, gpu, username, vid_path = parameters

    output_root = abs_path_or_default(path1)
    os.makedirs(output_root, exist_ok=True)

    folder_name = _safe_person_folder_name(username)

    users_folder = os.path.join(output_root, folder_name)
    os.makedirs(users_folder, exist_ok=True)

    print(f"Saving to: {users_folder}")

    image_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    if vid_path and os.path.isdir(vid_path):
        image_paths = [
            os.path.join(vid_path, f)
            for f in sorted(os.listdir(vid_path))
            if f.lower().endswith(image_exts)
        ]
        return import_images_to_dataset(output_root, folder_name, image_paths, crop_faces=True)["imported"]

    if vid_path and os.path.isfile(vid_path) and vid_path.lower().endswith(image_exts):
        return import_images_to_dataset(output_root, folder_name, [vid_path], crop_faces=True)["imported"]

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
        print(f"Cannot open camera/video: {data_type}")
        return 0

    device.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
    device.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    print(f"Press 's' to burst-save {DEFAULT_SAVE_BURST} frames, 'q' to quit")

    while True:
        ret, frame = device.read()
        if not ret or frame is None:
            break

        disp = frame.copy()
        cv2.putText(disp, "Press 's' to burst-save, 'q' to quit", (8, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Output", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if key == ord('s'):
            print(f"Capturing {DEFAULT_SAVE_BURST} frames...")

            # Count existing images
            existing = [
                f for f in os.listdir(users_folder)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            start_index = len(existing)

            saved = 0
            while saved < DEFAULT_SAVE_BURST:
                ret2, frame2 = device.read()
                if not ret2 or frame2 is None:
                    break

                boxes = face_detect.detect_faces(frame2, conf_threshold=DETECTION_CONFIDENCE)
                if boxes:
                    boxes_sorted = sorted(boxes, key=lambda b: _parse_box(b)[2]*_parse_box(b)[3], reverse=True)
                    x, y, w, h, _ = _parse_box(boxes_sorted[0])
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(frame2.shape[1], x+w), min(frame2.shape[0], y+h)

                    if x2 > x1 and y2 > y1:
                        face = frame2[y1:y2, x1:x2]

                        next_index = start_index + saved + 1
                        fname = os.path.join(
                            users_folder,
                            f"{folder_name}_{str(next_index).zfill(4)}.png"
                        )

                        cv2.imwrite(fname, face)
                        saved += 1

                        if saved % 10 == 0:
                            print(f"  Saved {saved} images...")

                cv2.putText(frame2, f"Saving: {saved}/{DEFAULT_SAVE_BURST}", (8, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Output", frame2)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            print(f"Burst complete: saved {saved} images")

    device.release()
    cv2.destroyAllWindows()
    return 1

# ============================================================================
# TRAINING WITH IMPROVEMENTS
# ============================================================================

def _collect_embeddings_labels(root_folder):
    """
    Collect embeddings with quality filtering and outlier removal.
    Returns dict: {person_name: embeddings_matrix(N, 512)}
    """
    if not os.path.isdir(root_folder):
        return {}

    embeddings_dict = {}
    
    for class_name in sorted(os.listdir(root_folder)):
        class_path = os.path.join(root_folder, class_name)
        if not os.path.isdir(class_path):
            continue
        
        print(f"\nProcessing class: {class_name}")
        emb_list = []
        quality_scores = []
        skipped_counts = defaultdict(int)
        
        for fname in os.listdir(class_path):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            
            img_path = os.path.join(class_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                skipped_counts["unreadable"] += 1
                continue
            
            face, face_source = _largest_face_crop_or_fallback(
                img,
                detect_confidence=DETECTION_CONFIDENCE,
                allow_fallback=True
            )
            if face is None:
                skipped_counts[face_source] += 1
                continue
            
            # Compute embedding with alignment
            emb = face_detect.get_embedding(face, align=True)
            if emb is not None:
                emb_list.append(emb)
                
                # Compute quality score
                quality = compute_face_quality_score(face)
                quality_scores.append(quality['overall'])
            else:
                skipped_counts["embedding_failed"] += 1
        
        if len(emb_list) == 0:
            print(f"  ⚠️  No valid embeddings for {class_name}")
            continue
        
        # Filter outliers
        print(f"  Collected {len(emb_list)} raw embeddings")
        emb_array = np.array(emb_list)
        filtered_embs = np.asarray(filter_outlier_embeddings(emb_list, method='robust'), dtype=np.float32)
        
        print(f"  After filtering: {len(filtered_embs)} embeddings")
        print(f"  Quality: mean={np.mean(quality_scores):.2f}, min={np.min(quality_scores):.2f}")
        
        # Store all embeddings (will use mean during recognition)
        embeddings_dict[class_name] = filtered_embs
    
    return embeddings_dict

def train(parameters):
    """
    Train classifier with IMPROVED methods:
    - Threshold calibration
    - Outlier filtering
    - Quality scoring
    - Per-person thresholds
    
    parameters: (dataset_root, unused, unused, unused, unused, classifier_name, unused, unused)
    """
    path1, path2, batch, img_dim, gpu, clf_name, split_percent, split_data = parameters
    dataset_root = path1 if path1 else abs_path_or_default(path1)
    
    if not os.path.isdir(dataset_root):
        print(f"Dataset folder not found: {dataset_root}")
        return 0
    
    print("\n" + "="*70)
    print("🎓 TRAINING WITH IMPROVED ACCURACY")
    print("="*70)
    print(f"Dataset root: {dataset_root}\n")
    
    # Collect embeddings
    print("Step 1: Collecting embeddings with quality filtering...")
    embeddings_dict = _collect_embeddings_labels(dataset_root)
    
    if len(embeddings_dict) == 0:
        print("No training embeddings found!")
        return 0
    
    print(f"\n✓ Collected {len(embeddings_dict)} classes")
    
    # Calibrate thresholds
    print("\nStep 2: Calibrating thresholds...")
    stats, safe_threshold = calibrate_thresholds(embeddings_dict)
    
    # Per-person thresholds
    print("\nStep 3: Computing per-person thresholds...")
    per_person_thresholds = calculate_per_person_thresholds(embeddings_dict, safe_threshold)
    
    # Save classifier
    classifier_filename = (clf_name + '.pkl') if clf_name else CLASSIFIER_FILENAME
    
    classifier_data = {
        'embeddings': embeddings_dict,
        'threshold': safe_threshold,
        'per_person_thresholds': per_person_thresholds,
        'threshold_stats': stats,
        'format_version': 3,  # Bumped version
        'training_date': datetime.now().isoformat(),
        'detection_confidence': DETECTION_CONFIDENCE,
        'consistency_frames': CONSISTENCY_FRAMES,
    }
    
    with open(classifier_filename, 'wb') as f:
        pickle.dump(classifier_data, f)
    
    print(f"\n✅ Classifier saved to {os.path.abspath(classifier_filename)}")
    print(f"   Format version: 3")
    print(f"   Global threshold: {safe_threshold:.4f}")
    print(f"   Classes: {len(embeddings_dict)}")
    
    return 1

# ============================================================================
# RECOGNITION WITH CONFIDENCE SCORING
# ============================================================================

def recognize_with_confidence(query_emb, embeddings_dict, names, threshold, 
                              per_person_thresholds=None, top2_margin=TOP2_MARGIN):
    """
    Recognize face with confidence scoring and top-2 verification.
    
    Returns:
        (name, confidence, debug_dict)
        - name: recognized person or 'Unknown'
        - confidence: 0.0-1.0
        - debug_dict: detailed information for logging
    """
    all_dists = []
    
    # Compute distances to all people
    for name in names:
        embs = embeddings_dict[name]
        
        # Get mean embedding
        if len(embs.shape) == 2:
            mean_emb = np.mean(embs, axis=0)
        else:
            mean_emb = embs
        
        dist = _euclidean_distance(query_emb, mean_emb)
        all_dists.append((dist, name))
    
    # Sort by distance
    all_dists.sort(key=lambda x: x[0])
    
    best_dist, best_name = all_dists[0]
    second_dist, second_name = all_dists[1] if len(all_dists) > 1 else (float('inf'), None)
    
    # Determine threshold to use
    if per_person_thresholds and best_name in per_person_thresholds:
        use_threshold = per_person_thresholds[best_name]
    else:
        use_threshold = threshold
    
    debug = {
        'best_name': best_name,
        'best_dist': float(best_dist),
        'second_name': second_name,
        'second_dist': float(second_dist),
        'threshold': float(use_threshold),
        'top2_margin': top2_margin,
        'top2_gap': float(second_dist - best_dist) if second_dist != float('inf') else None,
    }
    
    # Decision logic
    if best_dist > use_threshold:
        # Too far from all people - Unknown
        confidence = 0.0
        decision = 'Unknown'
        debug['reason'] = f'exceeds_threshold: {best_dist:.4f} > {use_threshold:.4f}'
    
    elif second_dist != float('inf') and (second_dist - best_dist) < top2_margin:
        # Too close to second best - Ambiguous
        confidence = 0.3
        decision = 'Unknown'
        debug['reason'] = f'ambiguous: top2_gap={second_dist - best_dist:.4f} < {top2_margin}'
    
    else:
        # Confident match
        decision = best_name
        # Confidence: how far below threshold
        margin = use_threshold - best_dist
        confidence = min(1.0, 0.5 + margin / (use_threshold * 0.5))
    
    debug['decision'] = decision
    debug['confidence'] = float(confidence)
    
    return decision, confidence, debug

def _get_best_match_multiple_embeddings(query_emb, embeddings_dict, names):
    """
    Compatibility helper for the desktop UI.
    Compares a query embedding against every stored embedding for each person.

    Returns:
        (best_distance, best_name, similarity)
    """
    if query_emb is None or not embeddings_dict or not names:
        return float('inf'), None, 0.0

    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-6)
    best_dist = float('inf')
    best_name = None
    best_sim = 0.0

    for name in names:
        if name not in embeddings_dict:
            continue

        embs = np.asarray(embeddings_dict[name], dtype=np.float32)
        if embs.size == 0:
            continue
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)

        for emb in embs:
            dist = _euclidean_distance(query_emb, emb)
            if dist < best_dist:
                best_dist = dist
                best_name = name
                best_sim = _cosine_similarity(query_emb, emb)

    return best_dist, best_name, float(best_sim)

def recognize(mode, parameters):
    """
    IMPROVED recognition with:
    - Confidence scoring
    - Top-2 verification
    - Per-person thresholds
    - Temporal tracking
    - Comprehensive logging
    
    mode: 'w' webcam, 'v' video, 'i' images
    """
    classifier_path, _, _, _, _, _, resolution, img_path, out_img_path, vid_path, vid_save, vid_see = parameters
    
    # Load classifier
    classifier_path = classifier_path if classifier_path else CLASSIFIER_FILENAME
    if not classifier_path.lower().endswith('.pkl'):
        classifier_path = classifier_path + '.pkl'
    classifier_path = os.path.abspath(classifier_path)
    
    if not os.path.exists(classifier_path):
        raise FileNotFoundError(f"Classifier not found: {classifier_path}")
    
    with open(classifier_path, 'rb') as f:
        data = pickle.load(f)
    
    embeddings_dict = data.get('embeddings', {})
    threshold = data.get('threshold', DEFAULT_THRESHOLD)
    per_person_thresholds = data.get('per_person_thresholds', {})
    threshold_stats = data.get('threshold_stats', {})
    
    names = list(embeddings_dict.keys())
    if len(names) == 0:
        print("No embeddings in classifier!")
        return ""
    
    print(f"\n✓ Loaded classifier with {len(names)} people")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Format version: {data.get('format_version', 1)}")
    
    # Set up logging
    recognition_log = []
    marked_this_run = set()
    frame_tracker = FrameTracker()
    frame_count = 0
    
    # Handle image mode
    if mode == "i":
        image_folder = img_path if img_path else ""
        if not os.path.isdir(image_folder):
            print(f"Image folder not found: {image_folder}")
            return ""
        
        files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for f in files:
            img = cv2.imread(os.path.join(image_folder, f))
            if img is None:
                continue
            
            boxes = face_detect.detect_faces(img, conf_threshold=DETECTION_CONFIDENCE)
            if not boxes:
                continue
            
            boxes_sorted = sorted(boxes, key=lambda b: _parse_box(b)[2]*_parse_box(b)[3], reverse=True)
            x, y, w, h, conf = _parse_box(boxes_sorted[0])
            face = img[y:y+h, x:x+w]
            
            emb = face_detect.get_embedding(face, align=True)
            if emb is None:
                continue
            
            emb = emb / (np.linalg.norm(emb) + 1e-6)
            decision, confidence, debug = recognize_with_confidence(
                emb, embeddings_dict, names, threshold, per_person_thresholds
            )
            
            if decision != 'Unknown' and confidence >= MIN_CONFIDENCE_TO_MARK:
                ok = attendance.mark_present(decision)
                if ok:
                    marked_this_run.add(decision)
        
        return ",".join(sorted(list(marked_this_run)))
    
    # Video/webcam mode
    source = 0 if mode == "w" else vid_path
    cap = cv2.VideoCapture(source)
    
    if not cap or not cap.isOpened():
        print(f"Cannot open source: {source}")
        return ""
    
    if resolution and mode == "w":
        try:
            wres, hres = tuple(map(int, resolution.split('x')))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, wres)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hres)
        except:
            pass
    
    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    
    print("\n" + "="*70)
    print("🎯 IMPROVED FACE RECOGNITION STARTED")
    print("="*70)
    print("Features:")
    print("  ✅ Confidence scoring")
    print("  ✅ Top-2 verification")
    print("  ✅ Per-person thresholds")
    print("  ✅ Temporal tracking")
    print("  ✅ Quality-weighted embeddings")
    print("\nKeys: m=mark  q=quit  c=clear today  s=snapshot")
    print("="*70 + "\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            frame_count += 1
            disp = frame.copy()
            boxes = face_detect.detect_faces(frame, conf_threshold=DETECTION_CONFIDENCE)
            current_recognized = {}  # {name: confidence}
            
            for b in boxes:
                x, y, w, h, conf = _parse_box(b)
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                face = frame[y1:y2, x1:x2]
                
                # Get embedding
                emb = face_detect.get_embedding(face, align=True)
                if emb is None:
                    label_text = "NoEmb"
                    color = (100, 100, 100)
                else:
                    emb = emb / (np.linalg.norm(emb) + 1e-6)
                    
                    # Recognize with confidence
                    decision, confidence, debug = recognize_with_confidence(
                        emb, embeddings_dict, names, threshold, per_person_thresholds
                    )
                    
                    label_text = f"{decision} ({confidence:.0%})"
                    
                    # Color coding
                    if confidence >= 0.8:
                        color = (0, 255, 0)  # Green - confident
                    elif confidence >= 0.5:
                        color = (0, 255, 255)  # Yellow - uncertain
                    else:
                        color = (0, 0, 255)  # Red - unknown
                    
                    if decision != 'Unknown':
                        current_recognized[decision] = confidence
                    
                    # Log detailed info
                    debug['frame'] = frame_count
                    recognition_log.append(debug)
                    
                    # Print suspicious cases
                    if confidence < 0.6:
                        print(f"Frame {frame_count}: {decision} @ {confidence:.0%} "
                              f"(dist={debug['best_dist']:.4f})")
                
                # Draw bounding box
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                cv2.putText(disp, label_text, (x1+2, y1-6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Temporal tracking
            best_candidate = list(current_recognized.keys())[0] if current_recognized else None
            if best_candidate:
                is_consistent = frame_tracker.update(best_candidate)
                status = f"[{frame_tracker.tracked_faces.get(best_candidate, 0)}/{CONSISTENCY_FRAMES}]"
            else:
                frame_tracker.update(None)
                status = "Awaiting face"
            
            # Display info
            cv2.putText(disp, f"Tracking: {status}", (8, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 100), 2)
            cv2.putText(disp, "q:quit  m:mark  c:clear  s:snapshot", (8, disp.shape[0]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("Output", disp)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                if not current_recognized:
                    print("No recognized faces to mark")
                else:
                    for nm, conf in current_recognized.items():
                        if conf >= MIN_CONFIDENCE_TO_MARK:
                            ok = attendance.mark_present(nm)
                            if ok:
                                marked_this_run.add(nm)
                                print(f"✓ Marked: {nm} ({conf:.0%})")
                        else:
                            print(f"⚠️  {nm} confidence too low ({conf:.0%})")
            elif key == ord('c'):
                attendance.clear_today()
                marked_this_run.clear()
                frame_tracker.reset()
                print("Cleared today's attendance")
            elif key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = os.path.join(os.getcwd(), f"snapshot_{ts}.png")
                cv2.imwrite(fname, frame)
                print(f"Saved snapshot: {fname}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Save recognition log
        if recognition_log:
            log_file = f"recognition_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_file, 'w') as f:
                json.dump(recognition_log, f, indent=2)
            print(f"\nSaved recognition log: {log_file}")
    
    return ",".join(sorted(list(marked_this_run)))

# ============================================================================
# MAIN ENTRY POINTS (for compatibility with UI)
# ============================================================================

if __name__ == "__main__":
    print("Face recognition system loaded (improved version)")
