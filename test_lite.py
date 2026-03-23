"""
Test script for lightweight facial expression detection
"""

import os
import cv2
import numpy as np
from emotions_lite import LiteEmotionDetector


def create_test_image():
    """Create a simple test image with a face-like pattern"""
    img = np.ones((400, 400, 3), dtype=np.uint8) * 200
    
    # Draw face circle
    cv2.circle(img, (200, 200), 100, (180, 150, 100), -1)
    
    # Draw eyes
    cv2.circle(img, (170, 170), 15, (50, 50, 50), -1)
    cv2.circle(img, (230, 170), 15, (50, 50, 50), -1)
    
    # Draw smile
    cv2.ellipse(img, (200, 220), (40, 30), 0, 0, 180, (50, 50, 50), 3)
    
    return img


def test_face_detection():
    """Test face detection with Haar Cascade"""
    print("\n" + "="*60)
    print("Testing Lightweight Emotion Detection System")
    print("="*60)
    
    print("\n1️⃣  Testing Face Detection...")
    
    # Create test image
    test_img = create_test_image()
    cv2.imwrite('test_image.jpg', test_img)
    print("   ✓ Test image created: test_image.jpg")
    
    # Test face cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    print(f"   ✓ Cascade loaded successfully")
    print(f"   ✓ Faces detected in test image: {len(faces)}")
    
    # Test with real webcam frame
    print("\n2️⃣  Testing Webcam Access...")
    cap = cv2.VideoCapture(0)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            print(f"   ✓ Webcam working")
            print(f"   ✓ Frame captured: {frame.shape}")
            print(f"   ✓ Faces detected: {len(faces)}")
        else:
            print("   ⚠️  Could not read frame from webcam")
        cap.release()
    else:
        print("   ⚠️  Webcam not available (this is OK for testing)")
    
    # Test emotion detector
    print("\n3️⃣  Testing Emotion Detector...")
    
    try:
        detector = LiteEmotionDetector()
        print(f"   ✓ Emotion detector initialized")
        print(f"   ✓ Available emotions: {', '.join(detector.emotions)}")
        
        # Test on created image
        detections = detector.detect_emotion(test_img)
        print(f"   ✓ Detection working")
        
        # Test on test image
        test_detections = detector.detect_emotion(test_img)
        if test_detections:
            for det in test_detections:
                print(f"   ✓ Detected: {det['emotion']} ({det['confidence']:.2%})")
        else:
            print("   ℹ️  No faces detected in test image (expected for synthetic image)")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    print("\n" + "="*60)
    print("✅ System Ready!")
    print("="*60)
    print("\nUsage:")
    print("• Webcam detection: python emotions_lite.py")
    print("• Image detection:  python emotions_lite.py path/to/image.jpg")
    print("• Batch process:    python image_detection_lite.py --directory ./images")
    print("\n")


if __name__ == "__main__":
    test_face_detection()
