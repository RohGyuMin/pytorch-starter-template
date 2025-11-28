"""
Data transformation and augmentation pipelines
"""
import torch
from torchvision import transforms
import numpy as np


class PreprocessingPipeline:
    """
    Industry-standard preprocessing pipeline
    """
    
    # MNIST specific statistics (Calculated from training set)
    # 현업에서는 이 값을 하드코딩하지 않고 EDA 단계에서 계산해서 config에 넣습니다.
    MEAN = (0.1307,)
    STD = (0.3081,)
    
    @classmethod
    def get_train_transforms(cls):
        """
        Get transformations for training data
        Includes heavy augmentation to prevent overfitting
        """
        return transforms.Compose([
            # 1. Tensor 변환 (0-255 -> 0-1)
            transforms.ToPILImage(),
            
            # 2. Data Augmentation (데이터 증강)
            # 현업 Tip: 과도한 변형은 오히려 학습을 방해하므로 적절한 범위 설정이 중요
            transforms.RandomRotation(10),  # -10 ~ 10도 회전
            transforms.RandomAffine(
                degrees=0, 
                translate=(0.1, 0.1),  # 10% 범위 내 이동
                scale=(0.9, 1.1),      # 90% ~ 110% 크기 조절
                shear=10               # 기울기
            ),
            
            # 3. 다시 텐서로
            transforms.ToTensor(),
            
            # 4. 정규화 (Normalization)
            # 학습 속도 향상 및 Local Minima 탈출에 도움
            transforms.Normalize(cls.MEAN, cls.STD),
            
            # 5. Random Erasing (선택적)
            # 이미지 일부를 지워서 모델이 부분적인 특징에만 의존하지 않게 함
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
        ])

    @classmethod
    def get_test_transforms(cls):
        """
        Get transformations for test/validation data
        Only deterministic transformations (No random augmentation)
        """
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(cls.MEAN, cls.STD)
        ])

    @classmethod
    def inverse_transform(cls, tensor):
        """
        Convert normalized tensor back to image for visualization
        """
        inv_normalize = transforms.Normalize(
            mean=[-m/s for m, s in zip(cls.MEAN, cls.STD)],
            std=[1/s for s in cls.STD]
        )
        return inv_normalize(tensor)
