"""
Configuration file for MNIST Digit Recognizer
"""
import torch
from pathlib import Path


class Config:
    """Model and training configuration"""
    
    # Paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    MODEL_DIR = PROJECT_ROOT / "models" / "checkpoints"
    SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"
    
    # Data
    TRAIN_CSV = DATA_DIR / "train.csv"
    TEST_CSV = DATA_DIR / "test.csv"
    
    # Model Architecture
    INPUT_CHANNELS = 1
    NUM_CLASSES = 10
    CONV_CHANNELS = [32, 64, 128]
    HIDDEN_DIM = 256
    DROPOUT_RATE = 0.5
    
    # Training
    BATCH_SIZE = 128
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Hardware
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4
    
    # Reproducibility
    RANDOM_SEED = 42
    
    # Kaggle
    KAGGLE_COMPETITION = "digit-recognizer"
    KAGGLE_BIN = "/home/roh/miniconda3/envs/torch/bin/kaggle"
    
    @classmethod
    def create_dirs(cls):
        """Create necessary directories"""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODEL_DIR.mkdir(parents=True, exist_ok=True)
