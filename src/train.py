import os
import pandas as pd
from src.data.dataset import LaneCuttingDataset
from src.models.detector import ObjectDetector
from src.models.classifier import LaneCuttingClassifier
from src.utils.metrics import calculate_metrics
from src.config.config import Config

def train_model():
    # Load configuration
    config = Config()

    # Prepare dataset
    train_dataset = LaneCuttingDataset(config.train_data_path)
    val_dataset = LaneCuttingDataset(config.val_data_path)

    # Initialize models
    detector = ObjectDetector(config)
    classifier = LaneCuttingClassifier(config)

    # Training loop
    for epoch in range(config.num_epochs):
        # Train detector
        detector.train(train_dataset)

        # Validate detector
        val_metrics = detector.validate(val_dataset)
        print(f'Epoch {epoch + 1}/{config.num_epochs}, Validation Metrics: {val_metrics}')

        # Train classifier
        classifier.train(train_dataset)

        # Validate classifier
        val_metrics = classifier.validate(val_dataset)
        print(f'Epoch {epoch + 1}/{config.num_epochs}, Validation Metrics: {val_metrics}')

    # Save models
    detector.save(config.detector_model_path)
    classifier.save(config.classifier_model_path)

if __name__ == "__main__":
    train_model()