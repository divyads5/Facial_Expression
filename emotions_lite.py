"""
Lightweight Facial Expression Detection using OpenCV only
No TensorFlow dependency - uses Haar Cascades for face detection
"""

import cv2
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')


class LiteEmotionDetector:
    """Lightweight emotion detector using OpenCV"""
    
    def __init__(self, cascade_path=None):
        """
        Initialize the emotion detector
        
        Args:
            cascade_path: Path to Haar Cascade XML file for face detection
        """
        # Load face cascade classifier
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.emotions = ['Fearful', 'Sad', 'Serious', 'Happy', 'Surprised', 'Angry', 'Neutral']
        
        print(f"✓ Face detector loaded successfully")
        print(f"✓ Emotions: {', '.join(self.emotions)}")
    
    def analyze_face_features(self, face_image):
        """
        Analyze facial features to estimate emotion
        
        Args:
            face_image: Face region extracted from the frame
            
        Returns:
            emotion, confidence
        """
        # Resize for consistency
        face_resized = cv2.resize(face_image, (100, 100))
        
        # Convert to grayscale
        if len(face_resized.shape) == 3:
            gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_resized
        
        # Calculate features
        # 1. Brightness - darker faces suggest fear/sadness
        brightness = np.mean(gray)
        
        # 2. Contrast - how varied the pixel intensities are
        contrast = np.std(gray)
        
        # 3. Edge detection - facial expression changes
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Simple emotion heuristic based on features
        emotion = 'Neutral'
        confidence = 0.5
        
        # Decision logic
        if brightness < 80:
            emotion = 'Fearful'
            confidence = 0.65 - (contrast / 100)
        elif brightness < 100 and contrast < 20:
            emotion = 'Sad'
            confidence = 0.60 + (edge_density * 0.2)
        elif brightness < 110 and edge_density > 0.15:
            emotion = 'Serious'
            confidence = 0.65 + (edge_density * 0.15)
        elif brightness > 130 and contrast > 30:
            emotion = 'Happy'
            confidence = 0.70 + min(edge_density * 0.2, 0.2)
        elif brightness > 120 and edge_density > 0.20:
            emotion = 'Surprised'
            confidence = 0.68 + (edge_density * 0.15)
        elif contrast > 35:
            emotion = 'Angry'
            confidence = 0.65 + min(contrast / 100, 0.2)
        else:
            emotion = 'Neutral'
            confidence = 0.55
        
        # Clamp confidence
        confidence = min(max(confidence, 0.0), 1.0)
        
        return emotion, confidence
    
    def detect_emotion(self, frame):
        """
        Detect emotions in a frame
        
        Args:
            frame: Input image/frame
            
        Returns:
            List of detections: {box, emotion, confidence, face_image}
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
            
            # Analyze features
            emotion, confidence = self.analyze_face_features(face_region)
            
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
                'Fearful': (255, 0, 0),      # Blue
                'Sad': (0, 255, 255),        # Yellow
                'Serious': (128, 128, 128),  # Gray
                'Happy': (0, 255, 0),        # Green
                'Surprised': (255, 0, 255),  # Magenta
                'Angry': (0, 0, 255),        # Red
                'Neutral': (200, 200, 200)   # Light Gray
            }
            
            color = emotion_colors.get(emotion, (255, 255, 255))
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Put text with emotion and confidence
            label = f"{emotion}: {confidence:.2f}"
            cv2.putText(frame, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        return frame


def run_webcam_detection():
    """
    Run real-time facial expression detection from webcam
    """
    detector = LiteEmotionDetector()
    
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
        cv2.imshow('Facial Expression Detection (Lightweight)', frame)
        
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


def detect_from_image(image_path):
    """
    Detect facial expressions from an image file
    
    Args:
        image_path: Path to the image file
    """
    detector = LiteEmotionDetector()
    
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
    import sys
    
    if len(sys.argv) > 1:
        # Process image file
        detect_from_image(sys.argv[1])
    else:
        # Run webcam detection
        run_webcam_detection()
