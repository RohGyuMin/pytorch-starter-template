#!/bin/bash
# 학습 -> 예측 -> 제출 -> 점수 확인 자동화 스크립트

echo "=== 1. 모델 학습 시작 ==="
/home/roh/miniconda3/envs/torch/bin/python train.py

echo ""
echo "=== 2. 예측 생성 ==="
/home/roh/miniconda3/envs/torch/bin/python predict.py

echo ""
echo "=== 3. Kaggle 제출 ==="
MESSAGE="${1:-Auto submission}"  # 첫 번째 인자를 메시지로 사용 (없으면 기본값)
/home/roh/miniconda3/envs/torch/bin/kaggle competitions submit -c digit-recognizer -f submission.csv -m "$MESSAGE"

echo ""
echo "=== 4. 30초 대기 (채점 시간) ==="
sleep 30

echo ""
echo "=== 5. 점수 확인 ==="
/home/roh/miniconda3/envs/torch/bin/python check_score.py
