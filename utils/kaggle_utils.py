"""
Kaggle API utilities
"""
import os
from typing import List, Dict, Any
from kaggle.api.kaggle_api_extended import KaggleApi
from config.config import Config


class KaggleManager:
    """Manager for Kaggle API interactions"""
    
    def __init__(self):
        """Initialize Kaggle API"""
        # Ensure API token is set if needed (though usually handled by ~/.kaggle/kaggle.json)
        # If the user was setting it manually in the script, we might want to support that via env vars
        # but for security, using the standard auth flow is better.
        
        self.api = KaggleApi()
        self.api.authenticate()
        self.competition = Config.KAGGLE_COMPETITION
        
    def get_recent_submissions(self, limit: int = 5) -> List[Any]:
        """
        Get recent submissions for the competition
        
        Args:
            limit: Number of submissions to retrieve
            
        Returns:
            List of submission objects
        """
        try:
            submissions = self.api.competition_submissions(self.competition)
            return submissions[:limit]
        except Exception as e:
            print(f"Error fetching submissions: {e}")
            return []
            
    def print_submissions(self, limit: int = 5) -> None:
        """Print formatted submission history"""
        submissions = self.get_recent_submissions(limit)
        
        print(f"\nRecent Submissions for {self.competition}:")
        print("=" * 80)
        
        for i, sub in enumerate(submissions):
            score = sub.publicScore if hasattr(sub, 'publicScore') else 'Pending...'
            # Handle case where score might be None even if attribute exists
            if score is None:
                score = "Pending..."
                
            print(f"{i+1}. Date: {sub.date}")
            print(f"   Message: {sub.description}")
            print(f"   Score: {score}")
            print(f"   Status: {sub.status}")
            print("-" * 80)

