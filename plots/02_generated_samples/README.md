# Generated Samples from Trained Diffusion Model

학습된 조건부 디퓨전 모델로 생성한 dark matter density maps 샘플들입니다.

## 📁 파일 설명

### 1. CFG Scale 비교 (Classifier-Free Guidance)

다양한 CFG scale 값으로 생성된 샘플들:

- **samples_cfg_1.0.png**: CFG scale = 1.0 (무조건부)
- **samples_cfg_1.5.png**: CFG scale = 1.5
- **samples_cfg_2.0.png**: CFG scale = 2.0 (기본값)
- **samples_cfg_3.0.png**: CFG scale = 3.0
- **samples_cfg_5.0.png**: CFG scale = 5.0 (강한 조건부)
- **cfg_scale_comparison.png**: 동일 파라미터에 대한 CFG scale 비교

> 💡 **CFG scale이 높을수록** 조건(cosmological parameters)을 더 강하게 반영하여 선명한 구조를 생성합니다.

### 2. 샘플 다양성 확인

- **diversity_same_parameters.png**: 동일한 cosmological parameters로 생성한 16개 샘플
  - DDIM의 stochastic variation을 확인
  - 같은 조건에서도 다양한 구조가 생성됨을 보여줌

### 3. Cosmological Parameter 범위별 샘플

Ωₘ (matter density parameter) 값에 따른 샘플 생성:

- **samples_low_omega_m.png**: 낮은 Ωₘ 값 (물질 밀도가 낮은 우주)
- **samples_mid_omega_m.png**: 중간 Ωₘ 값 (표준 우주)
- **samples_high_omega_m.png**: 높은 Ωₘ 값 (물질 밀도가 높은 우주)

> 🌌 Ωₘ 값에 따라 dark matter의 clustering 패턴이 달라집니다.

### 4. 파워스펙트럼 분석

- **power_spectrum_generated.png**: 생성된 샘플들의 파워스펙트럼
- **power_spectrum_real.png**: 실제 데이터의 파워스펙트럼
- **power_spectrum_comparison.png**: 생성 vs 실제 데이터 비교
  - 파란색: 실제 데이터 (Real)
  - 빨간색: 생성된 데이터 (Generated)

> 📊 파워스펙트럼은 우주의 대규모 구조를 분석하는 핵심 지표입니다.

### 5. 고해상도 개별 샘플

- **showcase_sample_01.png ~ 06.png**: 고품질 개별 샘플 (CFG=2.5, 100 steps)
  - 300 DPI 고해상도
  - 각 샘플의 cosmological parameters 표시
  - 논문이나 발표 자료에 활용 가능

## 🔬 생성 조건

- **모델**: SimpleUNet (128 base channels)
- **체크포인트**: Epoch 12, Val Loss = 0.0151
- **샘플링**: DDIM (50 steps, 고품질은 100 steps)
- **이미지 크기**: 256 × 256
- **조건**: 6개 cosmological parameters (Ωₘ, σ₈, Aₛₙ₁, Aₐ𝒈ₙ₁, Aₛₙ₂, Aₐ𝒈ₙ₂)

## 📈 주요 발견

1. **CFG 효과**: CFG scale 2.0~3.0에서 최적의 품질
2. **다양성**: 같은 파라미터에서도 충분한 variation 확보
3. **파워스펙트럼**: 실제 데이터와 매우 유사한 통계적 특성
4. **파라미터 의존성**: Ωₘ 값에 따라 명확히 다른 clustering 패턴

## 🎯 활용 방안

- **우주론 연구**: 다양한 cosmological parameters 조건에서의 dark matter 분포 시뮬레이션
- **데이터 증강**: 제한된 실제 데이터를 보완하는 synthetic 데이터 생성
- **파라미터 추정**: 관측 데이터로부터 cosmological parameters 역추정
- **교육**: 우주론 개념 및 대규모 구조 형성 시각화

## 📊 통계

- 총 샘플 수: 100+ 개
- 다양한 CFG scale: 5종
- Parameter 범위: 3종 (low/mid/high Ωₘ)
- 고해상도 showcase: 6개

---

**생성 날짜**: 2025-10-22  
**스크립트**: `generate_more_samples.py`

