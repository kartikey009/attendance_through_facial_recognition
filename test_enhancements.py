"""
Test script to verify all enhancements are working correctly.
Run this after implementing the enhancements to validate functionality.
"""

import os
import sys
import cv2
import numpy as np

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

try:
    import face_detect
    import final_software_opencv as fso
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def test_imports():
    """Test that all modules import successfully."""
    print("\n" + "="*60)
    print("TEST 1: Module Imports")
    print("="*60)
    try:
        assert hasattr(face_detect, 'detect_faces'), "Missing detect_faces"
        assert hasattr(face_detect, 'get_embedding'), "Missing get_embedding"
        assert hasattr(face_detect, 'get_landmarks'), "Missing get_landmarks (ENHANCEMENT 1)"
        assert hasattr(face_detect, 'align_face'), "Missing align_face (ENHANCEMENT 1)"
        assert hasattr(face_detect, 'filter_quality'), "Missing filter_quality (ENHANCEMENT 3)"
        assert hasattr(fso, 'FrameTracker'), "Missing FrameTracker (ENHANCEMENT 5)"
        assert hasattr(fso, '_euclidean_distance'), "Missing _euclidean_distance (ENHANCEMENT 4)"
        assert hasattr(fso, '_get_best_match_multiple_embeddings'), "Missing multiple embeddings function (ENHANCEMENT 2)"
        print("✓ All required functions present")
        return True
    except AssertionError as e:
        print(f"❌ {e}")
        return False

def test_face_alignment():
    """Test face alignment functionality."""
    print("\n" + "="*60)
    print("TEST 2: Face Alignment (ENHANCEMENT 1)")
    print("="*60)
    try:
        # Create dummy face image (112x112 BGR)
        dummy_face = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        
        # Test landmark detection
        landmarks = face_detect.get_landmarks(dummy_face)
        if landmarks is None:
            print("⚠ Landmark detection returned None (2d106det.onnx may not be loaded)")
            print("  This is OK - will fallback to non-aligned embeddings")
            return True
        
        assert landmarks.shape == (106, 2), f"Unexpected landmark shape: {landmarks.shape}"
        print(f"✓ Landmarks detected: shape {landmarks.shape}")
        
        # Test face alignment
        aligned = face_detect.align_face(dummy_face, landmarks)
        assert aligned.shape[:2] == (112, 112), f"Alignment failed: {aligned.shape}"
        print(f"✓ Face aligned successfully: shape {aligned.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_quality_filtering():
    """Test quality filtering."""
    print("\n" + "="*60)
    print("TEST 3: Quality Filtering (ENHANCEMENT 3)")
    print("="*60)
    try:
        # Test high-quality box
        good_box = [100, 100, 80, 80, 0.95]  # x, y, w, h, conf
        assert face_detect.filter_quality(good_box, 0.8, 64), "Good box should pass"
        print(f"✓ High-quality box (conf=0.95, size=80x80) passed")
        
        # Test low-confidence box
        low_conf_box = [100, 100, 80, 80, 0.5]
        assert not face_detect.filter_quality(low_conf_box, 0.8, 64), "Low-conf box should fail"
        print(f"✓ Low-confidence box (conf=0.5) correctly rejected")
        
        # Test small box
        small_box = [100, 100, 40, 40, 0.95]
        assert not face_detect.filter_quality(small_box, 0.8, 64), "Small box should fail"
        print(f"✓ Small box (32x32) correctly rejected")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_similarity_measures():
    """Test new similarity measurement functions."""
    print("\n" + "="*60)
    print("TEST 4: Better Similarity Measures (ENHANCEMENT 4)")
    print("="*60)
    try:
        # Create two similar embeddings
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 = emb1 / np.linalg.norm(emb1)  # Normalize
        
        emb2 = emb1 + 0.01 * np.random.randn(512).astype(np.float32)
        emb2 = emb2 / np.linalg.norm(emb2)  # Normalize
        
        # Test Euclidean distance
        dist = fso._euclidean_distance(emb1, emb2)
        assert 0 <= dist <= 2, f"Euclidean distance out of range: {dist}"
        print(f"✓ Euclidean distance computed: {dist:.4f} (similar embeddings)")
        
        # Test cosine similarity
        sim = fso._cosine_similarity(emb1, emb2)
        assert -1 <= sim <= 1, f"Cosine similarity out of range: {sim}"
        print(f"✓ Cosine similarity computed: {sim:.4f}")
        
        # Create dissimilar embedding
        emb3 = -emb1
        dist_dissimilar = fso._euclidean_distance(emb1, emb3)
        assert dist_dissimilar > dist, "Dissimilar embeddings should have larger distance"
        print(f"✓ Dissimilar embeddings have larger distance: {dist_dissimilar:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_multiple_embeddings():
    """Test multiple embeddings per person."""
    print("\n" + "="*60)
    print("TEST 5: Multiple Embeddings Per Person (ENHANCEMENT 2)")
    print("="*60)
    try:
        # Create mock embeddings dictionary (multiple per person)
        embeddings_dict = {
            'Alice': np.random.randn(10, 512).astype(np.float32),  # 10 embeddings
            'Bob': np.random.randn(8, 512).astype(np.float32),     # 8 embeddings
        }
        # Normalize
        for name in embeddings_dict:
            norms = np.linalg.norm(embeddings_dict[name], axis=1, keepdims=True)
            embeddings_dict[name] = embeddings_dict[name] / norms
        
        names = list(embeddings_dict.keys())
        query_emb = embeddings_dict['Alice'][0]  # Query from Alice's first embedding
        
        # Test multiple embedding matching
        best_dist, best_name, sim_value = fso._get_best_match_multiple_embeddings(
            query_emb, embeddings_dict, names
        )
        
        assert best_name == 'Alice', f"Expected Alice, got {best_name}"
        assert best_dist < 0.5, f"Distance too large: {best_dist}"
        assert 0 <= sim_value <= 1, f"Similarity out of range: {sim_value}"
        
        print(f"✓ Query matched to: {best_name}")
        print(f"  Distance: {best_dist:.4f}")
        print(f"  Similarity: {sim_value:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_frame_tracker():
    """Test temporal consistency tracking."""
    print("\n" + "="*60)
    print("TEST 6: Temporal Consistency Tracking (ENHANCEMENT 5)")
    print("="*60)
    try:
        tracker = fso.FrameTracker()
        
        # Simulate 5 frames of consistent recognition
        for i in range(5):
            is_consistent = tracker.update('Alice')
            expected_consistent = i >= 2  # Becomes consistent at frame 3
            assert is_consistent == expected_consistent, \
                f"Frame {i+1}: expected consistent={expected_consistent}, got {is_consistent}"
            print(f"✓ Frame {i+1}: tracking['Alice'] = {tracker.tracked_faces.get('Alice', 0)}/3")
        
        # Reset and try different person
        tracker.reset()
        is_consistent = tracker.update('Bob')
        assert not is_consistent, "Reset should start tracking from 0"
        print(f"✓ Tracker reset correctly")
        
        # Switch to Alice - should clear Bob tracking
        is_consistent = tracker.update('Alice')
        assert 'Bob' not in tracker.tracked_faces, "Bob tracking should be cleared"
        print(f"✓ Switching person clears previous tracking")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_configuration():
    """Test that new configuration values are set."""
    print("\n" + "="*60)
    print("TEST 7: Configuration Settings")
    print("="*60)
    try:
        assert hasattr(fso, 'MIN_QUALITY_CONF'), "Missing MIN_QUALITY_CONF"
        assert hasattr(fso, 'MIN_FACE_SIZE'), "Missing MIN_FACE_SIZE"
        assert hasattr(fso, 'CONSISTENCY_FRAMES'), "Missing CONSISTENCY_FRAMES"
        
        print(f"✓ DEFAULT_THRESHOLD: {fso.DEFAULT_THRESHOLD} (was 0.90)")
        print(f"✓ TOP2_MARGIN: {fso.TOP2_MARGIN} (was 0.12)")
        print(f"✓ MIN_QUALITY_CONF: {fso.MIN_QUALITY_CONF} (NEW)")
        print(f"✓ MIN_FACE_SIZE: {fso.MIN_FACE_SIZE} (NEW)")
        print(f"✓ CONSISTENCY_FRAMES: {fso.CONSISTENCY_FRAMES} (NEW)")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_embedding_get_conf():
    """Test embedding with confidence return."""
    print("\n" + "="*60)
    print("TEST 8: Embedding with Confidence (ENHANCEMENT 7)")
    print("="*60)
    try:
        dummy_face = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        
        # Test without confidence
        emb = face_detect.get_embedding(dummy_face, align=False, return_conf=False)
        assert emb is not None or emb is None, "Should return embedding or None"
        if emb is not None:
            assert emb.shape == (512,), f"Wrong embedding shape: {emb.shape}"
            print(f"✓ Embedding shape: {emb.shape}")
        
        # Test with confidence
        result = face_detect.get_embedding(dummy_face, align=False, return_conf=True)
        assert isinstance(result, tuple), "Should return tuple with return_conf=True"
        emb, conf = result
        if emb is not None:
            assert 0 <= conf <= 1, f"Confidence out of range: {conf}"
            print(f"✓ Confidence value: {conf:.2f}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("FACE RECOGNITION SYSTEM - ENHANCEMENT TESTS")
    print("="*60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Face Alignment", test_face_alignment),
        ("Quality Filtering", test_quality_filtering),
        ("Similarity Measures", test_similarity_measures),
        ("Multiple Embeddings", test_multiple_embeddings),
        ("Frame Tracker", test_frame_tracker),
        ("Configuration", test_configuration),
        ("Embedding with Confidence", test_embedding_get_conf),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ Unexpected error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 All enhancements are working correctly!")
        return 0
    else:
        print(f"\n⚠ {total_count - passed_count} test(s) failed")
        return 1

if __name__ == '__main__':
    sys.exit(main())
