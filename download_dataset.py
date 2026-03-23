"""
Helper script to download and prepare the FER2013 dataset
This is a guide for obtaining and using the FER2013 dataset
"""

import os
import csv
import numpy as np
import cv2
from pathlib import Path


def prepare_fer2013_dataset(csv_path, output_dir='fer2013_processed'):
    """
    Process FER2013 CSV file and organize images by emotion
    
    Download FER2013 from: https://www.kaggle.com/datasets/msambare/fer2013
    
    Args:
        csv_path: Path to fer2013.csv file
        output_dir: Directory to save organized images
    """
    if not os.path.exists(csv_path):
        print(f"✗ CSV file not found: {csv_path}")
        print("\nTo use the FER2013 dataset:")
        print("1. Download from: https://www.kaggle.com/datasets/msambare/fer2013")
        print("2. Extract the CSV file")
        print("3. Run: python prepare_dataset.py --csv path/to/fer2013.csv")
        return
    
    # Emotion mapping
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    for emotion in emotions:
        os.makedirs(os.path.join(output_dir, emotion), exist_ok=True)
    
    print(f"\n📊 Processing FER2013 dataset...")
    print(f"   CSV file: {csv_path}")
    print(f"   Output directory: {output_dir}")
    
    img_count = {emotion: 0 for emotion in emotions}
    total_count = 0
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        
        for row_idx, row in enumerate(reader):
            try:
                emotion_idx = int(row['emotion'])
                emotion = emotions[emotion_idx]
                
                # Convert string of pixel values to image
                pixel_data = row['pixels'].split(' ')
                pixel_array = np.array(pixel_data, dtype=np.uint8).reshape(48, 48)
                
                # Save image
                filename = f"{emotion}_{row_idx:05d}.jpg"
                filepath = os.path.join(output_dir, emotion, filename)
                cv2.imwrite(filepath, pixel_array)
                
                img_count[emotion] += 1
                total_count += 1
                
                if (row_idx + 1) % 1000 == 0:
                    print(f"   Processed {row_idx + 1} images...")
                    
            except Exception as e:
                print(f"   ✗ Error processing row {row_idx}: {e}")
    
    print(f"\n✓ Dataset processing complete!")
    print(f"   Total images: {total_count}")
    print("\n   Images by emotion:")
    for emotion in emotions:
        print(f"   - {emotion}: {img_count[emotion]} images")


def print_dataset_instructions():
    """Print instructions for obtaining the FER2013 dataset"""
    instructions = """
╔═══════════════════════════════════════════════════════════════╗
║         FER2013 DATASET DOWNLOAD INSTRUCTIONS                ║
╚═══════════════════════════════════════════════════════════════╝

STEP 1: Download Dataset
   • Visit: https://www.kaggle.com/datasets/msambare/fer2013
   • Log in with Kaggle account (create if needed)
   • Click 'Download' button
   • Extract the downloaded ZIP file

STEP 2: Locate the CSV File
   • Find: fer2013.csv
   • This file contains all 35,887 images in pixel format

STEP 3: Process the Dataset
   • Run: python download_dataset.py
   • This will organize images into emotion folders
   • Takes ~5-10 minutes

STEP 4: Train with Real Data
   • Update train_emotion_model.py
   • Change: dummy_data=True → dummy_data=False
   • Load images from fer2013_processed/ directory
   • Train: python train_emotion_model.py

DATASET DETAILS
   • Total images: 35,887
   • Image size: 48×48 pixels (grayscale)
   • Classes: 7 emotions
   • Emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise

EXPECTED RESULTS (after FER2013 training)
   • Training accuracy: ~70-75%
   • Validation accuracy: ~65-68%
   • With data augmentation and fine-tuning: ~70-72%

╔═══════════════════════════════════════════════════════════════╗
╚═══════════════════════════════════════════════════════════════╝
    """
    print(instructions)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download and process FER2013 dataset')
    parser.add_argument('--csv', type=str, help='Path to fer2013.csv file')
    parser.add_argument('--output', type=str, default='fer2013_processed', 
                       help='Output directory for processed images')
    
    args = parser.parse_args()
    
    if args.csv:
        prepare_fer2013_dataset(args.csv, args.output)
    else:
        print_dataset_instructions()
