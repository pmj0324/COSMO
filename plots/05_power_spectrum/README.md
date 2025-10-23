# Power Spectrum Analysis

## 설명

실제 이미지와 다양한 CFG scale로 생성된 이미지의 파워 스펙트럼을 비교 분석합니다.

## CFG Scales

- CFG = 1.0, 1.5, 2.0, 2.5, 3.0

## 파일 설명

### 메인 플롯 (참고 스타일)
- `power_spectrum_sample_XX.png`: 2-panel 플롯
  - 왼쪽: Representative Dark Matter Map
  - 오른쪽: Power Spectrum (Real + 모든 CFG, ±1σ 영역 포함)

### 상세 비교
- `power_spectrum_detailed_sample_XX.png`: 6-panel 플롯
  - 2D Power Spectrum (Real + 생성 이미지 2개)
  - 1D Radial Profile (모든 CFG 비교)
  - Power Ratio (Generated / Real)
  - Relative Difference (%)

### 개별 CFG 분석
- `sample_XX/power_spectrum_cfg_Y.Y.png`: 각 CFG별 상세 분석
  - 2D Power Spectrum (Real vs Generated)
  - 1D Power Spectrum 직접 비교
  - Ratio & Difference 그래프

## 분석 포인트

1. **2D Power Spectrum**: FFT 후 주파수 공간에서의 파워 분포
2. **1D Radial Profile**: 방향 평균된 파워 스펙트럼 (k에 대한 함수)
3. **Ratio**: 생성/실제 비율 (1에 가까울수록 유사)
4. **Difference**: 상대적 차이 (0%에 가까울수록 유사)

## 생성 정보

- Model: outputs_backup/checkpoint_best.pt
- Samples: 3개
- DDIM steps: 50
- Wavenumber range: k=1 ~ 128
