import os
import cv2
import xml.etree.ElementTree as ET
import torch
from torch.utils.data import Dataset
import numpy as np

class LaneCuttingDataset(Dataset):
    def __init__(self, image_dir, annotation_dir, transform=None):
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.transform = transform
        self.images = self.load_images()
        self.annotations = self.load_annotations()

    def load_images(self):
        """Load all image paths from the image directory."""
        image_files = []
        valid_extensions = ('.jpg', '.jpeg', '.png')
        
        for root, _, files in os.walk(self.image_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    image_files.append(os.path.join(root, file))
        
        return sorted(image_files)  # Sort to ensure consistent ordering

    def load_annotations(self):
        """Load and parse XML annotations."""
        annotations = []
        
        for img_path in self.images:
            # Convert image path to annotation path
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            xml_path = os.path.join(self.annotation_dir, base_name + '.xml')
            
            if os.path.exists(xml_path):
                tree = ET.parse(xml_path)
                root = tree.getroot()
                
                # Extract bounding boxes and labels
                boxes = []
                labels = []
                cutting = []
                
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    bbox = obj.find('bndbox')
                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)
                    
                    # Get cutting behavior if available
                    cut = obj.find('cutting')
                    is_cutting = 1 if cut is not None and cut.text.lower() == 'true' else 0
                    
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(name)
                    cutting.append(is_cutting)
                
                annotations.append({
                    'boxes': np.array(boxes, dtype=np.float32),
                    'labels': labels,
                    'cutting': np.array(cutting, dtype=np.int64)
                })
            else:
                # If no annotation exists, add empty annotation
                annotations.append({
                    'boxes': np.array([], dtype=np.float32).reshape(0, 4),
                    'labels': [],
                    'cutting': np.array([], dtype=np.int64)
                })
                
        return annotations

    def __len__(self):
        """Return the total number of samples."""
        return len(self.images)

    def __getitem__(self, idx):
        """Get a sample from the dataset.
        
        Args:
            idx (int): Index of the sample
            
        Returns:
            tuple: (image, target) where target is a dict containing boxes, labels and cutting behavior
        """
        # Load image
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        target = self.annotations[idx]
        
        # Apply transformations if specified
        if self.transform:
            image = self.apply_transform(image)
            
        return image, target

    def apply_transform(self, image):
        """Apply the specified transformations to the image.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Transformed image
        """
        if self.transform:
            return self.transform(image)
        return image