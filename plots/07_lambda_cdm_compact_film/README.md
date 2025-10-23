# Lambda-CDM Analysis - CompactUNet-FiLM (ch64)

## 설명

Lambda-CDM (Planck 2018)과 가장 유사한 cosmological parameters를 찾아,
그 조건으로 10번 반복 샘플링하여 파워 스펙트럼과 헤일로 카탈로그를 분석합니다.

## Lambda-CDM Parameters

- **Omega_m**: ~0.315
- **sigma_8**: ~0.811
- 나머지 파라미터들: 기본값

## 생성 설정

- **Model**: CompactUNet-FiLM (ch64)
- **CFG Scale**: 3.0 (고정)
- **Samples**: 10개 (같은 조건, 다른 노이즈)
- **DDIM steps**: 50

## 파일 설명

### 파워 스펙트럼 분석
- `power_spectrum_lambda_cdm.png`: 메인 파워 스펙트럼 플롯
  - 왼쪽: Representative Dark Matter Map
  - 오른쪽: Real vs Generated (평균 ±1σ)

### 헤일로 카탈로그 분석
- `hmf_comparison.png`: Halo Mass Function (HMF) 비교
  - 왼쪽: HMF 히스토그램 (Real vs Generated)
  - 오른쪽: 누적 HMF (Cumulative N(>M))
  - Threshold: 상위 5% 밀도 (95 percentile)

### 샘플 및 데이터
- `samples.png`: 생성된 10개 샘플 그리드
  - Real + Generated samples

- `lambda_cdm_samples.npz`: 모든 데이터
  - real_image
  - generated_00 ~ generated_09
  - condition, param_names

## 분석 포인트

### 파워 스펙트럼
- **다양성**: 같은 조건으로 생성해도 노이즈가 다르면 다양한 구조 생성
- **일관성**: 파워 스펙트럼은 비슷해야 함 (평균이 Real과 가까움)
- **CFG=3.0**: 조건을 강하게 반영하여 Lambda-CDM 특성 유지

### 헤일로 카탈로그
- **HMF 형태**: Real과 Generated의 HMF 분포가 유사한지 확인
- **헤일로 개수**: Real과 Generated의 헤일로 개수 비교
- **질량 분포**: 작은 헤일로부터 큰 헤일로까지 분포가 일치하는지 확인
