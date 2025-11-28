"""
Script to check Kaggle submission scores
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from utils.kaggle_utils import KaggleManager

# If you need to manually set the token, uncomment and set here:
# os.environ['KAGGLE_API_TOKEN'] = 'YOUR_TOKEN_HERE'
# Or better, place kaggle.json in ~/.kaggle/

def main():
    """Check and print scores"""
    # For backward compatibility with the user's previous setup, 
    # we can try to set the token if it was hardcoded before, 
    # but it's better practice to use the file.
    # The previous token was: KGAT_e39737418e304865bcbceaa316f3ab76
    # We will use it if environment variable is not set, just to ensure it works as before.
    if 'KAGGLE_API_TOKEN' not in os.environ and not os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json')):
         os.environ['KAGGLE_API_TOKEN'] = 'KGAT_e39737418e304865bcbceaa316f3ab76'

    try:
        manager = KaggleManager()
        manager.print_submissions()
    except Exception as e:
        print(f"Error: {e}")
        print("Please ensure you have set up your Kaggle API credentials.")
        print("Copy kaggle.json to ~/.kaggle/ or set KAGGLE_API_TOKEN environment variable.")

if __name__ == "__main__":
    main()
