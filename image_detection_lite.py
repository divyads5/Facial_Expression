"""
Batch process images for lightweight facial expression detection
"""

import os
import cv2
from emotions_lite import LiteEmotionDetector
import argparse


def process_directory(directory_path, output_dir='results'):
    """
    Process all images in a directory
    
    Args:
        directory_path: Path to directory containing images
        output_dir: Directory to save results
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    detector = LiteEmotionDetector()
    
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


def process_single_image(image_path):
    """
    Process a single image
    
    Args:
        image_path: Path to image
    """
    detector = LiteEmotionDetector()
    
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
    parser = argparse.ArgumentParser(description='Detect facial expressions in images (lightweight)')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to image directory')
    parser.add_argument('--output', type=str, default='results', help='Output directory for results')
    
    args = parser.parse_args()
    
    if args.image:
        process_single_image(args.image)
    elif args.directory:
        process_directory(args.directory, args.output)
    else:
        print("Usage:")
        print("  Single image: python image_detection_lite.py --image <image_path>")
        print("  Directory:    python image_detection_lite.py --directory <directory_path>")
