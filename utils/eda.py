"""
Exploratory Data Analysis (EDA) Tools
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.config import Config


class EDAManager:
    """Manager for Exploratory Data Analysis"""
    
    def __init__(self, config):
        self.config = config
        self.config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.report_dir = self.config.PROJECT_ROOT / "reports"
        self.report_dir.mkdir(exist_ok=True)
        
    def analyze_dataset(self):
        """Perform full dataset analysis"""
        print("Loading data for analysis...")
        train_df = pd.read_csv(self.config.TRAIN_CSV)
        
        # 1. Class Distribution Analysis
        self._analyze_distribution(train_df)
        
        # 2. Pixel Statistics
        self._calculate_statistics(train_df)
        
        # 3. Visualize Samples
        self._visualize_samples(train_df)
        
        print(f"\nAnalysis complete! Reports saved to {self.report_dir}")

    def _analyze_distribution(self, df):
        """Analyze and plot class distribution"""
        print("\n1. Analyzing Class Distribution...")
        labels = df.iloc[:, 0].values
        counts = Counter(labels)
        
        # Print stats
        total = len(labels)
        print(f"Total samples: {total}")
        for digit in range(10):
            count = counts[digit]
            percentage = (count / total) * 100
            print(f"Digit {digit}: {count} ({percentage:.2f}%)")
            
        # Plot
        plt.figure(figsize=(10, 6))
        sns.countplot(x=labels)
        plt.title('Distribution of Digits in Training Set')
        plt.xlabel('Digit')
        plt.ylabel('Count')
        plt.savefig(self.report_dir / 'class_distribution.png')
        plt.close()

    def _calculate_statistics(self, df):
        """Calculate pixel mean and std for normalization"""
        print("\n2. Calculating Pixel Statistics...")
        # Skip label column, normalize to 0-1
        pixels = df.iloc[:, 1:].values / 255.0
        
        mean = pixels.mean()
        std = pixels.std()
        
        print(f"Global Mean: {mean:.4f}")
        print(f"Global Std: {std:.4f}")
        print("-> Use these values in transforms.py")

    def _visualize_samples(self, df):
        """Save sample images for each digit"""
        print("\n3. Generating Sample Visualizations...")
        
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()
        
        for digit in range(10):
            # Get first sample of this digit
            sample = df[df.iloc[:, 0] == digit].iloc[0, 1:].values
            img = sample.reshape(28, 28)
            
            axes[digit].imshow(img, cmap='gray')
            axes[digit].set_title(f"Digit: {digit}")
            axes[digit].axis('off')
            
        plt.tight_layout()
        plt.savefig(self.report_dir / 'digit_samples.png')
        plt.close()


if __name__ == "__main__":
    # Standalone execution
    config = Config()
    eda = EDAManager(config)
    eda.analyze_dataset()
