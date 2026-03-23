# Facial Expression Recognition using OpenCV

A deep learning project to detect facial expressions (emotions) in real-time using OpenCV and Convolutional Neural Networks.

## Features

✅ **Real-time Detection**: Detect facial expressions from webcam  
✅ **Image Processing**: Process single images or entire directories  
✅ **Emotion Classes**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise  
✅ **Confidence Scores**: Get prediction confidence for each detection  
✅ **Visualization**: Color-coded bounding boxes and labels  
✅ **Model Training**: Train custom models with your own data  

## Project Structure

```
facial expression/
├── emotions.py                 # Main emotion detection module
├── train_emotion_model.py      # Model training script
├── image_detection.py          # Batch image processing
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model (Optional)

Generate and train a model with dummy data:

```bash
python train_emotion_model.py
```

**Output:**
- `emotion_model.h5` - Trained model
- `training_history.png` - Training performance plot

**Note:** The default training uses dummy data for demonstration. For production use, download the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) and modify the training script.

## Usage

### Real-time Webcam Detection

```bash
python -m emotions
```

**Controls:**
- `q` - Quit
- `s` - Save current frame

### Single Image Detection

```bash
python image_detection.py --image path/to/image.jpg
```

**Example:**
```bash
python image_detection.py --image photo.jpg
```

### Batch Directory Processing

```bash
python image_detection.py --directory path/to/images --output results
```

**Example:**
```bash
python image_detection.py --directory ./test_images --output ./detected_emotions
```

## Emotion Classes

The model recognizes 7 emotion categories:

| Emotion | Color | Description |
|---------|-------|-------------|
| 😠 **Angry** | Red | Intense negative emotion |
| 🤢 **Disgust** | Orange | Revulsion or disapproval |
| 😨 **Fear** | Blue | Apprehension or anxiety |
| 😊 **Happy** | Green | Joy or contentment |
| 😐 **Neutral** | Gray | No strong emotion |
| 😢 **Sad** | Yellow | Sorrow or unhappiness |
| 😲 **Surprise** | Magenta | Astonishment or shock |

## Model Architecture

The emotion detection model uses a Convolutional Neural Network (CNN):

```
Input (48×48×1)
    ↓
Conv2D (64) → BatchNorm → Conv2D (64) → MaxPool → Dropout
    ↓
Conv2D (128) → BatchNorm → Conv2D (128) → MaxPool → Dropout
    ↓
Conv2D (256) → BatchNorm → Conv2D (256) → MaxPool → Dropout
    ↓
Flatten → Dense (256) → BatchNorm → Dropout
    ↓
Dense (128) → BatchNorm → Dropout
    ↓
Dense (7 - Softmax)
```

## Dataset Information

### Recommended Dataset: FER2013

- **Size**: 35,887 images
- **Image Size**: 48×48 pixels (grayscale)
- **Classes**: 7 emotion categories
- **Download**: [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013)

### Using Custom Dataset

1. Organize images in folders by emotion:
   ```
   dataset/
   ├── angry/
   ├── disgust/
   ├── fear/
   ├── happy/
   ├── neutral/
   ├── sad/
   └── surprise/
   ```

2. Modify `train_emotion_model.py` to load your dataset

3. Train with custom data:
   ```bash
   python train_emotion_model.py
   ```

## Code Examples

### Using the EmotionDetector Class

```python
from emotions import EmotionDetector
import cv2

# Initialize detector
detector = EmotionDetector(model_path='emotion_model.h5')

# Load image
frame = cv2.imread('photo.jpg')

# Detect emotions
detections = detector.detect_emotion(frame)

# Draw results
frame = detector.draw_detections(frame, detections)

# Save or display
cv2.imwrite('result.jpg', frame)
```

### Processing Webcam Stream

```python
from emotions import run_webcam_detection

# Run real-time detection
run_webcam_detection(model_path='emotion_model.h5')
```

## Performance Tips

1. **Preprocessing**: Images are automatically resized to 48×48 and normalized
2. **Speed**: Use lower resolution input for faster processing
3. **Accuracy**: Training with more epochs improves results
4. **GPU**: Install CUDA-enabled TensorFlow for faster training:
   ```bash
   pip install tensorflow-gpu[and-cuda]
   ```

## Troubleshooting

### Model Not Found
```
✗ Model not found: emotion_model.h5
```
**Solution**: Train the model first
```bash
python train_emotion_model.py
```

### Webcam Not Working
```
✗ Error: Cannot open webcam
```
**Solutions**:
- Check if another application is using the webcam
- Try camera index 1 or 2 instead of 0:
  ```python
  cap = cv2.VideoCapture(1)  # Camera index
  ```

### Poor Detection Results
- Train with more data (use FER2013 dataset)
- Increase lighting in the room
- Ensure clear face visibility
- Adjust image preprocessing parameters

## Future Enhancements

- [ ] Add facial landmarks detection
- [ ] Implement multi-face tracking
- [ ] Add emotion intensity estimation
- [ ] Support for video file processing
- [ ] REST API for cloud deployment
- [ ] Mobile app integration
- [ ] Real-time statistics and analytics

## Requirements

- Python 3.8+
- OpenCV 4.5+
- TensorFlow 2.10+
- NumPy 1.21+

## License

This project is open source and available for educational and research purposes.

## References

- [FER2013 Paper](https://arxiv.org/abs/1307.0414)
- [OpenCV Documentation](https://docs.opencv.org/)
- [TensorFlow/Keras](https://www.tensorflow.org/)
- [Facial Expression Recognition Overview](https://en.wikipedia.org/wiki/Emotion_recognition)

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the code comments
3. Verify your dataset format
4. Check console output for error messages

---

**Happy emotion detecting! 😊**
