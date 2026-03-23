"""
Train a Convolutional Neural Network for Facial Expression Recognition
Uses the FER (Facial Expression Recognition) dataset structure
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import warnings

warnings.filterwarnings('ignore')


def build_emotion_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Build CNN model for emotion recognition
    
    Args:
        input_shape: Input image shape
        num_classes: Number of emotion classes
        
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        # Block 1
        Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), strides=(2, 2)),
        Dropout(0.25),
        
        # Block 2
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), strides=(2, 2)),
        Dropout(0.25),
        
        # Block 3
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), strides=(2, 2)),
        Dropout(0.25),
        
        # Fully connected layers
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def create_dummy_dataset(num_samples=1000, img_size=48):
    """
    Create dummy dataset for demonstration
    In production, use the FER2013 dataset
    
    Args:
        num_samples: Number of samples per emotion
        img_size: Image size (48x48 for FER2013)
        
    Returns:
        X_train, y_train, X_test, y_test
    """
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    num_emotions = len(emotions)
    
    X = []
    y = []
    
    print(f"\n📊 Creating dummy dataset...")
    print(f"   Samples per emotion: {num_samples}")
    print(f"   Total samples: {num_samples * num_emotions}")
    
    for emotion_idx in range(num_emotions):
        # Create random face-like images
        for i in range(num_samples):
            # Generate somewhat realistic face-like patterns
            img = np.random.randint(50, 200, (img_size, img_size), dtype=np.uint8)
            
            # Add some patterns based on emotion
            # Center region (face)
            center = img_size // 2
            size = img_size // 4
            
            # Vary intensity based on emotion for some visual difference
            if emotion_idx == 0:  # Angry
                img[center-size:center+size, center-size:center+size] = np.random.randint(30, 100, (2*size, 2*size))
            elif emotion_idx == 3:  # Happy
                img[center-size:center+size, center-size:center+size] = np.random.randint(150, 220, (2*size, 2*size))
            else:
                img[center-size:center+size, center-size:center+size] = np.random.randint(80, 180, (2*size, 2*size))
            
            X.append(img)
            y.append(emotion_idx)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    
    # Normalize
    X = X / 255.0
    X = X.reshape(X.shape + (1,))
    
    # One-hot encode labels
    y = to_categorical(y, num_emotions)
    
    # Split into train and test
    split_idx = int(0.8 * len(X))
    
    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_test = X[split_idx:]
    y_test = y[split_idx:]
    
    print(f"✓ Dataset created successfully")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    return X_train, y_train, X_test, y_test


def train_emotion_model(epochs=30, batch_size=32, dummy_data=True):
    """
    Train the emotion recognition model
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        dummy_data: Whether to use dummy data (True) or real FER2013 (False)
    """
    print("\n" + "="*60)
    print("Facial Expression Recognition - Model Training")
    print("="*60)
    
    # Create model
    print("\n🧠 Building model...")
    model = build_emotion_model()
    print("✓ Model built successfully")
    print(model.summary())
    
    # Load or create dataset
    if dummy_data:
        X_train, y_train, X_test, y_test = create_dummy_dataset(num_samples=500)
    else:
        print("\n⚠️  Real dataset training not implemented")
        print("   To use real data, download FER2013 dataset and process it")
        print("   For now, using dummy data for demonstration")
        X_train, y_train, X_test, y_test = create_dummy_dataset(num_samples=500)
    
    # Data augmentation
    print("\n📈 Setting up data augmentation...")
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    train_datagen.fit(X_train)
    print("✓ Data augmentation configured")
    
    # Train model
    print("\n🚀 Starting training...")
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=batch_size),
        epochs=epochs,
        validation_data=(X_test, y_test),
        steps_per_epoch=len(X_train) // batch_size,
        verbose=1
    )
    
    # Evaluate
    print("\n📊 Evaluating model...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"✓ Test Accuracy: {test_accuracy:.4f}")
    print(f"✓ Test Loss: {test_loss:.4f}")
    
    # Save model
    model_path = 'emotion_model.h5'
    model.save(model_path)
    print(f"\n✓ Model saved: {model_path}")
    
    # Plot training history
    plot_training_history(history)
    
    return model, history


def plot_training_history(history):
    """
    Plot training and validation metrics
    
    Args:
        history: Training history object
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("✓ Training history plot saved: training_history.png")
    plt.show()


if __name__ == "__main__":
    # Train the model
    model, history = train_emotion_model(epochs=30, batch_size=32, dummy_data=True)
    
    print("\n" + "="*60)
    print("✓ Training completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run 'python emotions.py' to detect emotions from webcam")
    print("2. Or use 'python emotions.py' and modify to load from an image")
    print("\nNote: For better results, train with the FER2013 dataset:")
    print("- Download from: https://www.kaggle.com/datasets/msambare/fer2013")
    print("- Preprocess and organize into emotion folders")
    print("- Modify create_dummy_dataset() to load real data")
