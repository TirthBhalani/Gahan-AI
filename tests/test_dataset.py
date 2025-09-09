import unittest
import os
import numpy as np
from src.data.dataset import LaneCuttingDataset
from torch.utils.data import DataLoader

class TestLaneCuttingDataset(unittest.TestCase):
    def setUp(self):
        self.image_dir = "path/to/test/images"
        self.annotation_dir = "path/to/test/annotations"
        self.dataset = LaneCuttingDataset(self.image_dir, self.annotation_dir)

    def test_load_images(self):
        images = self.dataset.load_images()
        self.assertTrue(len(images) > 0)
        self.assertTrue(all(os.path.exists(img) for img in images))

    def test_load_annotations(self):
        annotations = self.dataset.load_annotations()
        self.assertEqual(len(annotations), len(self.dataset.images))
        
        for ann in annotations:
            self.assertIn('boxes', ann)
            self.assertIn('labels', ann)
            self.assertIn('cutting', ann)
            
            self.assertTrue(isinstance(ann['boxes'], np.ndarray))
            self.assertTrue(isinstance(ann['labels'], list))
            self.assertTrue(isinstance(ann['cutting'], np.ndarray))

# Example usage
# Initialize dataset
dataset = LaneCuttingDataset(
    image_dir='path/to/images',
    annotation_dir='path/to/annotations',
    transform=your_transform_pipeline
)

# Create data loader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)

# Iterate over data
for images, targets in dataloader:
    # Your training loop here
    pass

if __name__ == '__main__':
    unittest.main()