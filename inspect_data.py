#!/usr/bin/env python3
"""
inspect_data.py

이 스크립트는 데이터 로더와 배치의 형태(shape) 및 통계 정보를 빠르게 확인하기 위한 도구입니다.
주요 역할:
 - `Config`를 사용해 프로젝트 설정을 로드합니다.
 - `create_data_loaders`를 호출하여 Train/Val/Test DataLoader를 생성합니다.
 - 각 DataLoader에 대해 데이터셋 길이와 첫 배치의 텐서 shape, dtype, min/max/mean/std 등을 출력합니다.

주의:
 - `create_data_loaders`는 필요 시 데이터 다운로드(예: Kaggle)를 시도할 수 있습니다.
 - Kaggle 설정이 없으면 다운로드 단계에서 오류가 발생할 수 있으니, 원하면 다운로드를 건너뛰도록 수정 가능합니다.
"""

import sys
from pathlib import Path

# 프로젝트 루트를 파이썬 경로에 추가하여 로컬 모듈을 임포트할 수 있게 합니다.
sys.path.append(str(Path(__file__).parent))

import torch
from config.config import Config
from utils.data_loader import create_data_loaders


def inspect_loader(name: str, loader: torch.utils.data.DataLoader) -> None:
    """주어진 DataLoader에 대해 요약 정보를 출력합니다.

    출력 항목:
    - 데이터셋 길이
    - 첫 배치의 이미지 텐서(shape, dtype, min, max)
    - 첫 배치의 라벨(shape, dtype, 샘플)
    - 단일 이미지의 mean/std 및 (채널, 높이, 너비)

    Args:
        name: 표시용 이름 (예: 'Train')
        loader: PyTorch DataLoader 인스턴스
    """
    dataset = loader.dataset
    print(f"{name} dataset length: {len(dataset)}")

    # DataLoader에서 배치를 가져와서 텐서 정보를 출력합니다.
    try:
        batch = next(iter(loader))
    except Exception as exc:
        print(f"  Could not fetch a batch from {name} loader: {exc}")
        return

    images, labels = batch
    # 이미지 텐서는 보통 (B, C, H, W) 또는 (B, H, W) 형태입니다.
    print(
        f"  Batch images: shape={images.shape}, dtype={images.dtype}, "
        f"min={images.min().item():.4f}, max={images.max().item():.4f}"
    )
    print(f"  Batch labels: shape={labels.shape}, dtype={labels.dtype}, sample={labels[:10].tolist()}")

    # 첫 번째 이미지를 골라 추가 통계 출력
    img = images[0]
    print(f"  Single image shape: {tuple(img.shape)}, mean={img.mean().item():.4f}, std={img.std().item():.4f}")
    if img.ndim == 3:
        # 채널이 있는 경우 (C, H, W)
        print(f"  Channels={img.shape[0]}, Height={img.shape[1]}, Width={img.shape[2]}")
    print("")


def main():
    """메인 실행 함수

    - `Config`를 읽고 필요한 디렉터리(모델 저장 등)를 생성합니다.
    - 데이터 로더를 생성한 후 각 로더를 `inspect_loader`로 검사합니다.
    """
    cfg = Config()

    # train.py와 동일하게 디렉터리를 만들어 주는 코드를 실행합니다.
    # 실패해도 진행할 수 있도록 예외를 무시합니다.
    try:
        cfg.create_dirs()
    except Exception:
        pass

    print("Creating data loaders (may download data if missing)...")
    train_loader, val_loader, test_loader = create_data_loaders(cfg)

    inspect_loader("Train", train_loader)
    inspect_loader("Validation", val_loader)
    inspect_loader("Test", test_loader)

    print("Inspection complete.")


if __name__ == "__main__":
    main()
