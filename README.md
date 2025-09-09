# Lane Cutting Behavior Detection

This project aims to build an efficient and accurate object detection model to detect lane cutting behavior from image sequences. The model will generate a `submission.csv` file with predictions for each vehicle instance in each frame, indicating whether lane cutting behavior is detected.

## Project Structure

- **data/**: Contains the datasets used for training, validation, and testing.
  - **Train/**: Training images organized by recording sessions.
  - **Val/**: Validation images organized by recording sessions.
  - **Test/**: Test images organized by recording sessions.
  - **submission.csv**: Final output file containing predictions for lane cutting behavior.

- **src/**: Source code for the project.
  - **config/**: Configuration settings for the project.
    - **config.py**: Contains paths and hyperparameters.
  - **data/**: Data handling and preprocessing scripts.
    - **dataset.py**: Defines the dataset class for loading images and annotations.
    - **preprocessing.py**: Functions for parsing XML annotations and preparing data.
    - **augmentation.py**: Data augmentation techniques to enrich the training dataset.
  - **models/**: Model architecture definitions.
    - **detector.py**: Object detection model architecture (e.g., YOLOv5, Faster R-CNN).
    - **classifier.py**: Classification model for predicting lane cutting behavior.
  - **utils/**: Utility functions for various tasks.
    - **xml_parser.py**: Functions for parsing PASCAL VOC XML files.
    - **visualizer.py**: Functions for visualizing predictions and annotations.
    - **metrics.py**: Functions for calculating evaluation metrics.
  - **train.py**: Main script for training the object detection model and classifier.

- **notebooks/**: Jupyter notebooks for data exploration and model evaluation.
  - **data_exploration.ipynb**: Explore the dataset and visualize data distributions.
  - **model_evaluation.ipynb**: Evaluate the trained model on validation/test data.

- **scripts/**: Scripts for data preparation and submission generation.
  - **prepare_data.py**: Prepares the dataset by parsing XML files.
  - **generate_submission.py**: Generates the final submission.csv file with predictions.

- **configs/**: Configuration files for model architecture and training parameters.
  - **model_config.yaml**: Contains model-specific configuration settings.

- **requirements.txt**: Lists required Python packages and their versions for the project.

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd lane-cutting-detection
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. Prepare the dataset by placing the training, validation, and test images in the respective directories under `data/`.

4. Run the training script:
   ```
   python src/train.py
   ```

5. After training, generate the submission file:
   ```
   python scripts/generate_submission.py
   ```

## Usage

- Use the provided Jupyter notebooks for data exploration and model evaluation.
- Modify configuration settings in `src/config/config.py` and `configs/model_config.yaml` as needed.

## License

This project is licensed under the MIT License.