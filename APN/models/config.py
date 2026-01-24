"""
Configuration for APN model
"""

class APNConfig:
    """APN Configuration"""
    
    # Model
    NUM_PARTS = 6
    FEATURE_DIM = 256  # Per part (Khan et al. 2023)
    PRETRAINED = True
    
    # Input
    INPUT_HEIGHT = 384
    INPUT_WIDTH = 190
    
    # Training
    BATCH_SIZE = 32
    NUM_EPOCHS = 60
    LEARNING_RATE = 0.00035  # Khan et al. 2023: 3.5e-4 optimal for Market-1501
    WEIGHT_DECAY = 5e-4
    STEP_SIZE = 40
    GAMMA = 0.1
    
    # Loss
    LOSS_METHOD = 3  # 1: Part CE + Triplet, 2: Simple CE, 3: Local + Global ID
    USE_TRIPLET_LOSS = True
    TRIPLET_MARGIN = 0.3
    TRIPLET_WEIGHT = 1.0
    
    # Data Augmentation
    RANDOM_FLIP = True
    RANDOM_CROP = False
    RANDOM_ERASING = True
    COLOR_JITTER = True
    
    # Normalization
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Evaluation
    EVAL_STEP = 5
    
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
