# config.py

# Configuration settings for Lane Cutting Behavior Detection project

import os

class Config:
    # Directories
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'Train')
    VAL_DIR = os.path.join(DATA_DIR, 'Val')
    TEST_DIR = os.path.join(DATA_DIR, 'Test')
    SUBMISSION_FILE = os.path.join(DATA_DIR, 'submission.csv')

    # Hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    EPOCHS = 50
    IMAGE_SIZE = (640, 640)  # Width, Height

    # Model settings
    MODEL_TYPE = 'YOLOv5'  # Options: 'YOLOv5', 'Faster R-CNN'
    PRETRAINED_WEIGHTS = os.path.join(BASE_DIR, 'weights', 'yolov5s.pt')  # Example path for YOLOv5

    # Other settings
    USE_AUGMENTATION = True
    SEED = 42

    @staticmethod
    def display():
        print("Configuration Settings:")
        for key, value in vars(Config).items():
            if not key.startswith('__'):
                print(f"{key}: {value}")