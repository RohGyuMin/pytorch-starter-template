"""
Prediction script for MNIST Digit Recognizer
"""
import sys
import torch
import pandas as pd
from pathlib import Path
from typing import List

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config.config import Config
from models.cnn_model import create_model
from utils.data_loader import create_data_loaders


@torch.no_grad()
def predict(model: torch.nn.Module, test_loader, device) -> List[int]:
    """
    Generate predictions for test data
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run on
        
    Returns:
        List of predicted labels
    """
    model.eval()
    predictions = []
    
    print("Generating predictions...")
    for images, _ in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        predictions.extend(predicted.cpu().numpy().tolist())
    
    return predictions


def load_best_model(config) -> torch.nn.Module:
    """
    Load the best saved model
    
    Args:
        config: Configuration object
        
    Returns:
        Loaded model
    """
    # Find best model checkpoint
    checkpoints = list(config.MODEL_DIR.glob("best_model_*.pth"))
    
    if not checkpoints:
        raise FileNotFoundError(
            f"No model checkpoints found in {config.MODEL_DIR}. "
            "Please train the model first using train.py"
        )
    
    # Get the latest checkpoint (or highest accuracy)
    best_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
    
    print(f"Loading model from: {best_checkpoint}")
    
    # Create model and load weights
    model = create_model(config)
    checkpoint = torch.load(best_checkpoint, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Model loaded successfully!")
    print(f"Validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    return model


def save_submission(predictions: List[int], config) -> None:
    """
    Save predictions to CSV for Kaggle submission
    
    Args:
        predictions: List of predicted labels
        config: Configuration object
    """
    submission_df = pd.DataFrame({
        'ImageId': range(1, len(predictions) + 1),
        'Label': predictions
    })
    
    submission_df.to_csv(config.SUBMISSION_PATH, index=False)
    print(f"\nSubmission saved to: {config.SUBMISSION_PATH}")
    print(f"Total predictions: {len(predictions)}")


def main():
    """Main prediction function"""
    # Configuration
    config = Config()
    
    print("="*60)
    print("MNIST Digit Recognizer - Prediction")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print("="*60 + "\n")
    
    # Load data
    _, _, test_loader = create_data_loaders(config)
    
    # Load best model
    model = load_best_model(config)
    
    # Generate predictions
    predictions = predict(model, test_loader, config.DEVICE)
    
    # Save submission
    save_submission(predictions, config)
    
    print("\n" + "="*60)
    print("Prediction completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
