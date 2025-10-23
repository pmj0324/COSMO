# CFG Scale Comparison

## 설명

같은 조건(cosmological parameters)에 대해 다양한 CFG (Classifier-Free Guidance) scale로 생성한 이미지를 실제 이미지와 비교합니다.

## CFG Scales

- **CFG = 1.0**: Unconditional + Conditional (기본)
- **CFG = 1.5**: 약간의 조건 강조
- **CFG = 2.0**: 적당한 조건 강조 (권장)
- **CFG = 2.5**: 강한 조건 강조
- **CFG = 3.0**: 매우 강한 조건 강조

## 파일 설명

### 간단한 비교
- `cfg_comparison_sample_XX.png`: 실제 이미지 + 다양한 CFG scale 생성 이미지 나란히 비교

### 자세한 비교
- `cfg_detailed_sample_XX.png`: 
  - 실제 이미지
  - 생성된 이미지 (각 CFG scale별)
  - 차이 맵 (Difference)
  - 절대 차이 맵 (Absolute Difference)
  - 통계 (MSE, MAE, Correlation 등)

## 관찰 포인트

1. **CFG가 낮을수록**: 더 다양한 생성, 조건 제어 약함
2. **CFG가 높을수록**: 조건에 더 충실, 다양성 감소
3. **CFG = 2.0**: 일반적으로 균형잡힌 선택

## 생성 정보

- Model: outputs_backup/checkpoint_best.pt
- Samples: 5개
- DDIM steps: 50
- Date: 1761171794.58479
