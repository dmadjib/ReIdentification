"""
Data preprocessing and augmentation utilities
"""

import torch
from torchvision import transforms
from PIL import Image


class APNTransform:
    """
    Data preprocessing and augmentation for APN
    Based on Khan et al. (2023)
    """
    
    def __init__(self, height=256, width=128, is_train=True):
        """
        Initialize transforms
        
        Args:
            height (int): Target image height
            width (int): Target image width
            is_train (bool): Training or testing mode
        """
        self.height = height
        self.width = width
        self.is_train = is_train
        
        # ImageNet statistics
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        if is_train:
            # Training augmentation
            self.transform = transforms.Compose([
                transforms.Resize((height, width)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.Pad(10),
                transforms.RandomCrop((height, width)),
                transforms.ColorJitter(
                    brightness=0.25,
                    contrast=0.15,
                    saturation=0.25,
                    hue=0.15
                ),
                transforms.ToTensor(),
                normalize,
                transforms.RandomErasing(
                    p=0.5,
                    scale=(0.02, 0.4),
                    ratio=(0.3, 3.3),
                    value='random'
                )
            ])
        else:
            # Testing - only resize and normalize
            self.transform = transforms.Compose([
                transforms.Resize((height, width)),
                transforms.ToTensor(),
                normalize
            ])
    
    def __call__(self, img):
        """
        Apply transform to image
        
        Args:
            img: PIL Image or path to image
        
        Returns:
            torch.Tensor: Transformed image
        """
        if isinstance(img, str):
            img = Image.open(img).convert('RGB')
        
        return self.transform(img)


def get_train_transform(height=256, width=128):
    """Get training transform"""
    return APNTransform(height=height, width=width, is_train=True)


def get_test_transform(height=256, width=128):
    """Get testing transform"""
    return APNTransform(height=height, width=width, is_train=False)
