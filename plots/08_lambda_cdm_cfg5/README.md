# Lambda-CDM Analysis (Physically Proper) - Original UNet-128

## 설명

물리적으로 정확한 방법으로 Lambda-CDM 조건의 파워 스펙트럼과 헤일로 카탈로그를 분석합니다.

## 개선 사항

### 파워 스펙트럼
1. ✅ DC 제거 (평균 빼기)
2. ✅ 정규화 (1/N²)
3. ✅ 물리적 k-grid 생성 (fftfreq 사용)
4. ✅ k 단위: h Mpc⁻¹
5. ✅ χ² 및 k 영역별 상대 오차 계산

### 헤일로 카탈로그
1. ✅ 각 맵마다 상대적 임계치 (95 percentile per map)
2. ✅ 형태학적 필터링 (erosion-dilation)
3. ✅ 최소 픽셀 필터 (min_pixels=4)
4. ✅ Percolation 아티팩트 억제

### 물리적 단위
1. ✅ Box size: 25.0 Mpc/h
2. ✅ 2D 맵 축: Distance [Mpc/h]
3. ✅ 파워 스펙트럼 k: h Mpc⁻¹

## Lambda-CDM Parameters (Planck 2018)

- **Omega_m**: ~0.315
- **sigma_8**: ~0.811

## 생성 설정

- **Model**: Original UNet-128
- **CFG Scale**: 5.0 (강한 조건 제어)
- **Samples**: 10개 (같은 조건, 다른 노이즈)
- **DDIM steps**: 50

## 파일 설명

- `power_spectrum_lambda_cdm.png`: 파워 스펙트럼 분석
  - 왼쪽: Dark Matter Map (25×25 Mpc/h)
  - 오른쪽: P(k) with χ²_ν, k-domain errors

- `hmf_comparison.png`: HMF 비교
  - 왼쪽: HMF 히스토그램
  - 오른쪽: Cumulative N(>M)
  - 임계치: 각 맵마다 상위 5%

- `samples.png`: 10개 샘플 그리드

- `lambda_cdm_samples.npz`: 전체 데이터

## 검증 메트릭

- **χ²_ν** (Reduced chi-squared): 1에 가까울수록 좋음
- **Relative Error by k-domain**: 
  - Low-k (< 1): Large scale structures
  - Mid-k (1~5): Intermediate scales
  - High-k (> 5): Small scale structures

## 주의사항

- 2D 투영 데이터로 HMF는 근사치
- 물리적 3D 분석은 볼륨 데이터 필요
- Threshold percentile 조정 가능 (95% 기본)
