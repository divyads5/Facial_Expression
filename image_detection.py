"""
Batch process images for facial expression detection
"""

import os
import cv2
from emotions import EmotionDetector
import argparse


def process_directory(directory_path, model_path='emotion_model.h5', output_dir='results'):
    """
    Process all images in a directory
    
    Args:
        directory_path: Path to directory containing images
        model_path: Path to emotion model
        output_dir: Directory to save results
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    detector = EmotionDetector(model_path)
    
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [f for f in os.listdir(directory_path) 
                   if f.lower().endswith(supported_formats)]
    
    print(f"\n🖼️  Processing {len(image_files)} images from: {directory_path}")
    
    for idx, image_file in enumerate(image_files, 1):
        image_path = os.path.join(directory_path, image_file)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"  ✗ [{idx}/{len(image_files)}] Error loading: {image_file}")
            continue
        
        detections = detector.detect_emotion(image)
        image = detector.draw_detections(image, detections)
        
        output_path = os.path.join(output_dir, f"result_{image_file}")
        cv2.imwrite(output_path, image)
        
        print(f"  ✓ [{idx}/{len(image_files)}] {image_file}")
        if detections:
            for i, det in enumerate(detections):
                print(f"      Face {i+1}: {det['emotion']} ({det['confidence']:.2%})")
        else:
            print(f"      No faces detected")
    
    print(f"\n✓ All results saved to: {output_dir}")


def process_single_image(image_path, model_path='emotion_model.h5'):
    """
    Process a single image
    
    Args:
        image_path: Path to image
        model_path: Path to emotion model
    """
    detector = EmotionDetector(model_path)
    
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"✗ Error: Cannot load image: {image_path}")
        return
    
    detections = detector.detect_emotion(image)
    image = detector.draw_detections(image, detections)
    
    output_path = f"result_{os.path.basename(image_path)}"
    cv2.imwrite(output_path, image)
    
    print(f"\n✓ Result saved: {output_path}")
    print(f"Detected {len(detections)} face(s):")
    
    for i, detection in enumerate(detections, 1):
        print(f"  Face {i}: {detection['emotion']} ({detection['confidence']:.2%} confidence)")
    
    # Display result
    cv2.imshow('Emotion Detection Result', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detect facial expressions in images')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to image directory')
    parser.add_argument('--model', type=str, default='emotion_model.h5', help='Path to emotion model')
    parser.add_argument('--output', type=str, default='results', help='Output directory for results')
    
    args = parser.parse_args()
    
    if args.image:
        process_single_image(args.image, args.model)
    elif args.directory:
        process_directory(args.directory, args.model, args.output)
    else:
        print("Usage:")
        print("  Single image: python image_detection.py --image <image_path>")
        print("  Directory:    python image_detection.py --directory <directory_path>")
