#!/bin/bash
# Facial Expression Detection - Quick Start (Linux/Mac)

echo ""
echo "╔═════════════════════════════════════════════════════╗"
echo "║  Facial Expression Detection - OpenCV Project      ║"
echo "║  Emotions: Fearful, Sad, Serious, Happy, etc.      ║"
echo "╚═════════════════════════════════════════════════════╝"
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "⚠️  Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies if needed
pip install -q -r requirements_lite.txt

echo ""
echo "🎯 Choose an option:"
echo ""
echo "   1) Real-time webcam detection"
echo "   2) Process single image"
echo "   3) Process directory of images"
echo "   4) Run tests"
echo "   5) Exit"
echo ""

read -p "Enter choice (1-5): " choice

case $choice in
    1)
        echo ""
        echo "📹 Starting webcam emotion detection..."
        echo "    Controls: Press 'q' to quit, 's' to save frame"
        echo ""
        python3 emotions_lite.py
        ;;
    2)
        echo ""
        read -p "Enter image path: " image_path
        python3 emotions_lite.py "$image_path"
        ;;
    3)
        echo ""
        read -p "Enter directory path: " dir_path
        read -p "Enter output directory [results]: " output_dir
        output_dir=${output_dir:-results}
        python3 image_detection_lite.py --directory "$dir_path" --output "$output_dir"
        ;;
    4)
        echo ""
        echo "🧪 Running system tests..."
        echo ""
        python3 test_lite.py
        ;;
    5)
        echo "Exiting..."
        ;;
    *)
        echo "Invalid choice"
        ;;
esac
