"""
Data loading utilities for MNIST dataset
"""
import os
import zipfile
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, Optional
import numpy as np


from sklearn.model_selection import StratifiedShuffleSplit
from utils.transforms import PreprocessingPipeline

class MNISTDataset(Dataset):
    """Custom Dataset for MNIST data from CSV"""
    
    def __init__(self, data: pd.DataFrame, is_train: bool = True, transform=None):
        """
        Args:
            data: DataFrame containing MNIST data
            is_train: Whether this is training data (has labels)
            transform: PyTorch transforms to apply
        """
        self.is_train = is_train
        self.transform = transform
        
        if is_train:
            self.labels = data.iloc[:, 0].values
            self.images = data.iloc[:, 1:].values.astype(np.uint8) # Keep as uint8 for transforms
        else:
            self.labels = None
            self.images = data.values.astype(np.uint8)
        
        # Reshape to (H, W) - transforms will handle channel dimension
        self.images = self.images.reshape(-1, 28, 28)
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        image = self.images[idx]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            # Fallback if no transform provided
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0) / 255.0
        
        if self.is_train:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return image, label
        else:
            return image, torch.tensor(0)  # Dummy label for test


def download_data(config) -> None:
    """
    Download MNIST data from Kaggle if not exists
    
    Args:
        config: Configuration object
    """
    if config.TRAIN_CSV.exists():
        print("Data already exists. Skipping download.")
        return
    
    print("Downloading data from Kaggle...")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download
    os.system(
        f"{config.KAGGLE_BIN} competitions download "
        f"-c {config.KAGGLE_COMPETITION} -p {config.DATA_DIR}"
    )
    
    # Extract
    zip_path = config.DATA_DIR / f"{config.KAGGLE_COMPETITION}.zip"
    if zip_path.exists():
        print("Extracting data...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(config.DATA_DIR)
        print("Data downloaded and extracted successfully!")
    else:
        raise FileNotFoundError("Failed to download data from Kaggle")


def create_data_loaders(
    config,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders
    
    Args:
        config: Configuration object
        val_split: Validation split ratio
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Download data if needed
    download_data(config)
    
    # Load training data
    print("Loading training data...")
    train_df = pd.read_csv(config.TRAIN_CSV)
    
    # Stratified Split
    # 현업 Tip: 클래스 비율을 유지하며 나누는 것이 중요합니다.
    split = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=config.RANDOM_SEED)
    
    # Get indices for split
    # We need labels for stratification
    labels = train_df.iloc[:, 0].values
    
    for train_idx, val_idx in split.split(train_df, labels):
        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]
    
    # Create Datasets with Transforms
    train_dataset = MNISTDataset(
        train_data, 
        is_train=True,
        transform=PreprocessingPipeline.get_train_transforms()
    )
    
    val_dataset = MNISTDataset(
        val_data, 
        is_train=True,
        transform=PreprocessingPipeline.get_test_transforms()
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == 'cuda' else False
    )
    
    # Load test data
    print("Loading test data...")
    test_df = pd.read_csv(config.TEST_CSV)
    test_dataset = MNISTDataset(
        test_df, 
        is_train=False,
        transform=PreprocessingPipeline.get_test_transforms()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == 'cuda' else False
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader
