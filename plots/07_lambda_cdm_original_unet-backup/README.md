# Lambda-CDM Power Spectrum Analysis - Original UNet-128

## 설명

Lambda-CDM (Planck 2018)과 가장 유사한 cosmological parameters를 찾아,
그 조건으로 10번 반복 샘플링하여 파워 스펙트럼을 분석합니다.

## Lambda-CDM Parameters

- **Omega_m**: ~0.315
- **sigma_8**: ~0.811
- 나머지 파라미터들: 기본값

## 생성 설정

- **Model**: Original UNet-128
- **CFG Scale**: 3.0 (고정)
- **Samples**: 10개 (같은 조건, 다른 노이즈)
- **DDIM steps**: 50

## 파일 설명

- `power_spectrum_lambda_cdm.png`: 메인 파워 스펙트럼 플롯
  - 왼쪽: Representative Dark Matter Map
  - 오른쪽: Real vs Generated (평균 ±1σ)
  
- `samples.png`: 생성된 10개 샘플 그리드
  - Real + Generated samples

- `lambda_cdm_samples.npz`: 모든 데이터
  - real_image
  - generated_00 ~ generated_09
  - condition, param_names

## 분석 포인트

- **다양성**: 같은 조건으로 생성해도 노이즈가 다르면 다양한 구조 생성
- **일관성**: 파워 스펙트럼은 비슷해야 함 (평균이 Real과 가까움)
- **CFG=3.0**: 조건을 강하게 반영하여 Lambda-CDM 특성 유지
