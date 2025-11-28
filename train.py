"""
Main training script for MNIST Digit Recognizer
"""
import sys
import torch
import random
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config.config import Config
from models.cnn_model import create_model
from utils.data_loader import create_data_loaders
from utils.trainer import Trainer


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Main training function"""
    # Configuration
    config = Config()
    config.create_dirs()
    
    # Set seed
    set_seed(config.RANDOM_SEED)
    
    print("="*60)
    print("MNIST Digit Recognizer - Training")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Epochs: {config.NUM_EPOCHS}")
    print("="*60 + "\n")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(config)
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    print(f"Model created with {model.count_parameters():,} parameters\n")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader
    )
    
    # Train
    history = trainer.train()
    
    # Print final results
    print("\nTraining Summary:")
    print(f"  Best Validation Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"  Model saved to: {trainer.best_model_path}")
    
    return trainer


if __name__ == "__main__":
    trainer = main()
