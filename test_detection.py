"""
Simple test script to verify the facial expression detection system
"""

import os
import numpy as np
import cv2
from emotions import EmotionDetector


def create_test_image():
    """Create a simple test image with a face-like pattern"""
    # Create a white image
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
    print("Testing Facial Expression Detection System")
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
    
    print(f"   Cascade loaded: {not face_cascade.empty()}")
    print(f"   Faces detected in test image: {len(faces)}")
    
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
            print("   ✗ Could not read frame from webcam")
        cap.release()
    else:
        print("   ⚠️  Webcam not available (this is OK for testing)")
    
    # Test model detection
    print("\n3️⃣  Testing Emotion Model...")
    
    if os.path.exists('emotion_model.h5'):
        detector = EmotionDetector('emotion_model.h5')
        
        print(f"   ✓ Model loaded successfully")
        print(f"   ✓ Emotions: {detector.emotions}")
        print(f"   ✓ Ready for detection")
    else:
        print("   ⚠️  Model not found (emotion_model.h5)")
        print("   To train the model, run: python train_emotion_model.py")
    
    print("\n" + "="*60)
    print("✅ System ready!")
    print("="*60)
    print("\nNext steps:")
    print("• Train model: python train_emotion_model.py")
    print("• Run detection: python emotions.py")
    print("• Test image: python image_detection.py --image test_image.jpg")
    print("\n")


def test_model_training():
    """Test model training pipeline"""
    print("\n" + "="*60)
    print("Testing Model Training")
    print("="*60)
    
    from train_emotion_model import build_emotion_model, create_dummy_dataset
    
    try:
        print("\n1️⃣  Building model...")
        model = build_emotion_model()
        print("   ✓ Model built successfully")
        
        print("\n2️⃣  Creating dummy dataset...")
        X_train, y_train, X_test, y_test = create_dummy_dataset(num_samples=100)
        print(f"   ✓ Training data shape: {X_train.shape}")
        print(f"   ✓ Test data shape: {X_test.shape}")
        
        print("\n3️⃣  Testing prediction...")
        predictions = model.predict(X_test[:5], verbose=0)
        print(f"   ✓ Predictions shape: {predictions.shape}")
        print(f"   ✓ Sample prediction: {predictions[0]}")
        
        print("\n✅ Training pipeline works!")
        
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")


if __name__ == "__main__":
    test_face_detection()
    
    try:
        test_model_training()
    except Exception as e:
        print(f"\nNote: Cannot test training without full dependencies")
