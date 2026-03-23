"""
Facial Expression Detection using OpenCV and Deep Learning
Detects emotions: angry, disgust, fear, happy, neutral, sad, surprise
"""

import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import warnings

warnings.filterwarnings('ignore')


class EmotionDetector:
    """Detects facial expressions in images and video streams"""
    
    def __init__(self, model_path='emotion_model.h5', cascade_path=None):
        """
        Initialize the emotion detector
        
        Args:
            model_path: Path to the trained emotion recognition model
            cascade_path: Path to Haar Cascade XML file for face detection
        """
        # Load face cascade classifier
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        
        # Load pre-trained emotion model if it exists
        self.model = None
        self.model_loaded = False
        
        if os.path.exists(model_path):
            try:
                self.model = load_model(model_path)
                self.model_loaded = True
                print(f"✓ Model loaded successfully: {model_path}")
            except Exception as e:
                print(f"✗ Error loading model: {e}")
                print("  Please train the model first or ensure the model path is correct")
        else:
            print(f"✗ Model not found: {model_path}")
            print("  Please train the model first using train_emotion_model.py")
    
    def preprocess_face(self, face_image, target_size=(48, 48)):
        """
        Preprocess face image for emotion prediction
        
        Args:
            face_image: Face region extracted from the frame
            target_size: Target size for the model input
            
        Returns:
            Preprocessed image array
        """
        # Resize to model input size
        face_resized = cv2.resize(face_image, target_size)
        
        # Convert to grayscale if needed
        if len(face_resized.shape) == 3:
            face_resized = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        
        # Normalize pixel values
        face_array = img_to_array(face_resized)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0
        
        return face_array
    
    def detect_emotion(self, frame):
        """
        Detect emotions in a frame
        
        Args:
            frame: Input image/frame
            
        Returns:
            List of detections: (face_region, emotion, confidence)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        detections = []
        
        for (x, y, w, h) in faces:
            face_region = gray[y:y+h, x:x+w]
            
            emotion = "Unknown"
            confidence = 0.0
            
            if self.model_loaded:
                try:
                    # Preprocess and predict
                    processed_face = self.preprocess_face(face_region)
                    predictions = self.model.predict(processed_face, verbose=0)
                    
                    emotion_idx = np.argmax(predictions[0])
                    emotion = self.emotions[emotion_idx]
                    confidence = float(predictions[0][emotion_idx])
                except Exception as e:
                    print(f"Error during prediction: {e}")
            
            detections.append({
                'box': (x, y, w, h),
                'emotion': emotion,
                'confidence': confidence,
                'face_image': face_region
            })
        
        return detections
    
    def draw_detections(self, frame, detections):
        """
        Draw detection results on the frame
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Annotated frame
        """
        for detection in detections:
            x, y, w, h = detection['box']
            emotion = detection['emotion']
            confidence = detection['confidence']
            
            # Color coding for emotions
            emotion_colors = {
                'Angry': (0, 0, 255),      # Red
                'Disgust': (0, 165, 255),  # Orange
                'Fear': (255, 0, 0),       # Blue
                'Happy': (0, 255, 0),      # Green
                'Neutral': (128, 128, 128),# Gray
                'Sad': (0, 255, 255),      # Yellow
                'Surprise': (255, 0, 255)  # Magenta
            }
            
            color = emotion_colors.get(emotion, (255, 255, 255))
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Put text with emotion and confidence
            label = f"{emotion}: {confidence:.2f}" if confidence > 0 else emotion
            cv2.putText(frame, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        return frame


def run_webcam_detection(model_path='emotion_model.h5'):
    """
    Run real-time facial expression detection from webcam
    
    Args:
        model_path: Path to the trained emotion model
    """
    detector = EmotionDetector(model_path)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ Error: Cannot open webcam")
        return
    
    print("\n📹 Starting webcam facial expression detection...")
    print("Controls: Press 'q' to quit, 's' to save frame")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("✗ Error reading frame")
            break
        
        # Resize for faster processing
        frame = cv2.resize(frame, (800, 600))
        
        # Detect emotions
        detections = detector.detect_emotion(frame)
        
        # Draw results
        frame = detector.draw_detections(frame, detections)
        
        # Add frame info
        info_text = f"Faces detected: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display
        cv2.imshow('Facial Expression Detection', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n✓ Closing webcam...")
            break
        elif key == ord('s'):
            filename = f'emotion_frame_{frame_count}.jpg'
            cv2.imwrite(filename, frame)
            print(f"✓ Frame saved: {filename}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()


def detect_from_image(image_path, model_path='emotion_model.h5'):
    """
    Detect facial expressions from an image file
    
    Args:
        image_path: Path to the image file
        model_path: Path to the emotion model
    """
    detector = EmotionDetector(model_path)
    
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"✗ Error: Cannot load image: {image_path}")
        return
    
    detections = detector.detect_emotion(image)
    
    image = detector.draw_detections(image, detections)
    
    # Save result
    output_path = f"result_{os.path.basename(image_path)}"
    cv2.imwrite(output_path, image)
    print(f"✓ Result saved: {output_path}")
    
    # Display
    cv2.imshow('Facial Expression Detection', image)
    print(f"\nDetected {len(detections)} face(s)")
    for i, detection in enumerate(detections):
        print(f"  Face {i+1}: {detection['emotion']} ({detection['confidence']:.2%} confidence)")
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Run webcam detection
    run_webcam_detection()
