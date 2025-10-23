# Power Spectrum Analysis - CompactUNet-FiLM (ch64)

## 설명

CompactUNet with FiLM conditioning (base_channels=64)으로 생성한 이미지의 파워 스펙트럼 분석입니다.

## 모델 정보

- **Model**: CompactUNet
- **Conditioning**: FiLM (Feature-wise Linear Modulation)
- **Base Channels**: 64
- **Channel Mults**: (1, 2, 4)
- **Checkpoint**: outputs_unet_variants/compact_film_ch64/checkpoint_best.pt

## CFG Scales

- CFG = 1.0, 1.5, 2.0, 2.5, 3.0

## 파일 설명

### 메인 플롯
- `power_spectrum_sample_XX.png`: 2-panel 플롯
  - 왼쪽: Representative Dark Matter Map
  - 오른쪽: Power Spectrum (Real + 모든 CFG, ±1σ 영역 포함)

### 상세 비교
- `power_spectrum_detailed_sample_XX.png`: 6-panel 플롯
  - 2D Power Spectrum (Real + 생성 이미지 2개)
  - 1D Radial Profile (모든 CFG 비교)
  - Power Ratio (Generated / Real)
  - Relative Difference (%)

## 분석 포인트

1. **2D Power Spectrum**: FFT 후 주파수 공간에서의 파워 분포
2. **1D Radial Profile**: 방향 평균된 파워 스펙트럼 (k에 대한 함수)
3. **Ratio**: 생성/실제 비율 (1에 가까울수록 유사)
4. **Difference**: 상대적 차이 (0%에 가까울수록 유사)

## vs 기본 UNet

기본 UNet (128 channels, 4-level) 결과는 `plots/05_power_spectrum/`에 있습니다.
두 모델의 성능을 비교할 수 있습니다.

## 생성 정보

- Model: CompactUNet-FiLM (ch64)
- Samples: 3개
- DDIM steps: 50
- Wavenumber range: k=1 ~ 128
