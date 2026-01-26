"""
Data preprocessing and augmentation utilities
"""

from torchvision import transforms
from PIL import Image
from src.APN.models.config import APNConfig


class APNTransform:
    """
    Data preprocessing and augmentation for APN
    Based on Khan et al. (2023)
    """
    
    def __init__(self, is_train=True, config=None):
        """
        Initialize transforms
        
        Args:
            is_train (bool): Training or testing mode
            config: APNConfig object
        """
        self.config = config or APNConfig()
        self.height = self.config.INPUT_HEIGHT
        self.width = self.config.INPUT_WIDTH
        self.is_train = is_train
        
        # ImageNet statistics
        normalize = transforms.Normalize(
            mean=self.config.MEAN,
            std=self.config.STD
        )
        
        if is_train:
            # Training augmentation
            tf_list = [transforms.Resize((self.height, self.width))]
            
            if self.config.RANDOM_FLIP:
                tf_list.append(transforms.RandomHorizontalFlip(p=0.5))
            
            if self.config.PAD > 0:
                tf_list.append(transforms.Pad(self.config.PAD))
                
            if self.config.RANDOM_CROP:
                tf_list.append(transforms.RandomCrop((self.height, self.width)))
            
            if self.config.COLOR_JITTER:
                tf_list.append(transforms.ColorJitter(
                    brightness=self.config.COLOR_JITTER_BRIGHTNESS,
                ))
            
            tf_list.extend([
                transforms.ToTensor(),
                normalize,
            ])
            
            if self.config.RANDOM_ERASING:
                 tf_list.append(transforms.RandomErasing(p=0.5))

            self.transform = transforms.Compose(tf_list)
        else:
            # Testing - only resize and normalize
            self.transform = transforms.Compose([
                transforms.Resize((self.height, self.width)),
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
