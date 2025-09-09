import cv2
import numpy as np
import random

def augment_image(image):
    """Apply a random combination of augmentations to an image.
    
    Args:
        image (np.array): Input image
        
    Returns:
        np.array: Augmented image
    """
    # Apply augmentations with some probability
    if random.random() > 0.5:
        image = random_flip(image)
    
    if random.random() > 0.5:
        image = random_crop(image, crop_size=(0.8, 0.8))
        
    if random.random() > 0.5:
        scale = random.uniform(0.8, 1.2)
        image = random_scale(image, scale_factor=scale)
        
    return image

def random_flip(image):
    """Randomly flip image horizontally.
    
    Args:
        image (np.array): Input image
        
    Returns:
        np.array: Flipped image
    """
    return cv2.flip(image, 1)  # 1 for horizontal flip

def random_crop(image, crop_size):
    """Randomly crop image to given size ratio.
    
    Args:
        image (np.array): Input image
        crop_size (tuple): Target size ratio (width, height)
        
    Returns:
        np.array: Cropped image
    """
    height, width = image.shape[:2]
    target_h = int(height * crop_size[0])
    target_w = int(width * crop_size[1])
    
    # Calculate random crop coordinates
    x = random.randint(0, width - target_w)
    y = random.randint(0, height - target_h)
    
    cropped = image[y:y+target_h, x:x+target_w]
    return cv2.resize(cropped, (width, height))

def random_scale(image, scale_factor):
    """Scale image by random factor.
    
    Args:
        image (np.array): Input image
        scale_factor (float): Scale multiplier
        
    Returns:
        np.array: Scaled image
    """
    height, width = image.shape[:2]
    new_height = int(height * scale_factor)
    new_width = int(width * scale_factor)
    
    scaled = cv2.resize(image, (new_width, new_height))
    
    # Pad or crop to maintain original size
    if scale_factor > 1.0:
        # Crop center
        start_y = (new_height - height) // 2
        start_x = (new_width - width) // 2
        scaled = scaled[start_y:start_y+height, start_x:start_x+width]
    else:
        # Pad with zeros
        pad_h = (height - new_height) // 2
        pad_w = (width - new_width) // 2
        scaled = cv2.copyMakeBorder(scaled, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT)
        
    return scaled

def augment_dataset(images):
    """Apply augmentations to a list of images.
    
    Args:
        images (list): List of input images
        
    Returns:
        list: Augmented images
    """
    augmented_images = []
    for img in images:
        augmented_images.append(augment_image(img))
    return augmented_images