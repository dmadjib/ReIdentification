"""
Configuration for APN model
"""

class APNConfig:
    """APN Configuration"""
    
    # Model
    NUM_PARTS = 6
    FEATURE_DIM = 256  # Per part (Khan et al. 2023)
    PRETRAINED = True
    STN_LOCALIZATION_DIM = 256
    
    # Input
    INPUT_HEIGHT = 384
    INPUT_WIDTH = 190
    
    # Training
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    OPTIMIZER = 'sgd'  # 'sgd' or 'adam'
    LEARNING_RATE = 0.001
    MOMENTUM = 0.9  # For SGD
    WEIGHT_DECAY = 5e-4
    STEP_SIZE = 40
    GAMMA = 0.1
    
    # Loss
    LOSS_METHOD = 3  # 1: Part CE + Triplet, 2: Simple CE, 3: Local + Global ID
    USE_TRIPLET_LOSS = True
    TRIPLET_MARGIN = 0.3
    TRIPLET_WEIGHT = 1.9  # λ parameter from paper
    
    # Data Augmentation
    RANDOM_FLIP = True
    RANDOM_CROP = True
    RANDOM_ERASING = False
    COLOR_JITTER = True
    COLOR_JITTER_BRIGHTNESS = 0.15
    PAD = 10
    
    # Normalization
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Evaluation
    EVAL_STEP = 5
    EVAL_MAX_RANK = 50
    DIST_MAT_BATCH = 2000
    
    # Checkpoint
    SAVE_DIR = './checkpoints'
    CHECKPOINT_STEP = 20
    
    # Logging
    LOG_STEP = 50
    
    @classmethod
    def display(cls):
        """Display configuration"""
        print("APN Configuration:")
        print("=" * 50)
        for attr in dir(cls):
            if not attr.startswith('_') and attr.isupper():
                print(f"  {attr}: {getattr(cls, attr)}")
        print("=" * 50)
