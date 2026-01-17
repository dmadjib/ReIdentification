"""
Configuration for APN model
"""

class APNConfig:
    """Configuration class for APN model"""
    
    # Model Architecture
    NUM_PARTS = 6  # Number of horizontal parts
    FEATURE_DIM = 512  # Feature dimension per part
    PRETRAINED = True  # Use ImageNet pretrained weights
    
    # Input Image
    INPUT_HEIGHT = 256
    INPUT_WIDTH = 128
    
    # Training
    BATCH_SIZE = 32
    NUM_EPOCHS = 120
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 5e-4
    STEP_SIZE = 40  # Learning rate decay step
    GAMMA = 0.1  # Learning rate decay factor
    
    # Loss
    USE_TRIPLET_LOSS = False
    TRIPLET_MARGIN = 0.3
    
    # Data Augmentation
    RANDOM_FLIP = True
    RANDOM_CROP = False
    RANDOM_ERASING = True
    COLOR_JITTER = True
    
    # Normalization (ImageNet statistics)
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Evaluation
    EVAL_STEP = 10  # Evaluate every N epochs
    
    # Checkpoint
    SAVE_DIR = './checkpoints'
    
    @classmethod
    def display(cls):
        """Display configuration"""
        print("APN Configuration:")
        print("=" * 50)
        for attr in dir(cls):
            if not attr.startswith('_') and attr.isupper():
                print(f"  {attr}: {getattr(cls, attr)}")
        print("=" * 50)


if __name__ == "__main__":
    APNConfig.display()
