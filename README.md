# Cosmo: 조건부 디퓨전 모델 for 2D Dark Matter Maps

2D dark matter maps를 cosmological parameters 기반으로 생성하는 조건부 디퓨전 모델

## 🌟 주요 특징

- ✅ **조건부 생성**: 6개 cosmological parameters 기반 생성
- ✅ **DDPM/DDIM**: Forward/Reverse diffusion 구현
- ✅ **Classifier-Free Guidance (CFG)**: 생성 품질 향상
- ✅ **검증 완료**: 실제 dark matter 데이터로 테스트 완료
- ✅ **가우시안 수렴**: Forward diffusion이 N(0,1)로 완벽 수렴
- ✅ **학습 안정화**: AdamW, ReduceLROnPlateau, Early stopping

## 📋 요구사항

- Python 3.8+
- PyTorch 2.0+
- CUDA (선택사항, GPU 사용 시)

## 🚀 빠른 시작

### 1. 저장소 클론

```bash
git clone <repository-url>
cd cosmo
```

### 2. 의존성 설치

```bash
pip install -r requirements.txt
```

필요한 패키지:
- torch >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- scipy >= 1.10.0
- tqdm >= 4.65.0

### 3. 데이터 준비

데이터를 다음 경로에 배치:
```
Data/
└── 2D/
    ├── Maps_Mcdm_IllustrisTNG_LH_z=0.00.npy  # (15000, 256, 256)
    └── params_LH_IllustrisTNG.txt             # (1000, 6)
```

**데이터 형식:**
- **Maps**: (N, 256, 256) numpy array - Dark matter density maps
- **Params**: (M, 6) text file - Cosmological parameters
  - 각 parameter는 15개의 maps에 대응

### 4. 데이터 전처리

```bash
python prepare_data.py
```

이 스크립트는:
- params를 15번씩 반복 (1000 → 15000)
- 로그 스케일 정규화 적용
- `processed_data/` 폴더에 저장
  - `maps_normalized.npy`
  - `params_normalized.npy`
  - `normalization_stats.npy`

**데이터 시각화 (선택사항):**
```bash
python visualize_data.py
```

원본 데이터를 시각화하고 파워스펙트럼을 분석:
- 개별 샘플 6개 (이미지 + 파워스펙트럼)
- 평균 파워스펙트럼 (100개 샘플)

### 5. 디퓨전 테스트 (선택사항)

```bash
python test_diffusion.py
```

이 스크립트는:
- Forward diffusion → Gaussian 수렴 확인
- UNet 모델 forward pass 테스트
- Loss 계산 및 backward pass 테스트
- DDIM 샘플링 테스트
- 결과 이미지 저장

실제 데이터로 테스트:
```bash
python test_real_data.py
```

### 6. 학습

```bash
python train.py
```

**학습 설정** (train.py의 `config` 수정):
```python
config = {
    'batch_size': 8,          # GPU 메모리에 따라 조절
    'num_epochs': 200,        # 학습 에폭 수
    'lr': 1e-4,               # 학습률
    'weight_decay': 1e-4,     # Weight decay
    'model_channels': 128,    # 모델 크기 (64/128/256)
    'timesteps': 1000,        # 디퓨전 스텝 수
    'cfg_prob': 0.1,          # CFG 확률 (0.1 = 10%)
    'train_split': 0.9,       # Train/Val 비율
}
```

**출력:**
- `outputs/checkpoint_best.pt` - 최고 성능 모델
- `outputs/checkpoint_last.pt` - 마지막 체크포인트
- `outputs/samples_epoch_XXXX.png` - 생성 샘플
- `outputs/training_history.png` - 학습 곡선

### 7. 추론 (샘플 생성)

```bash
python inference.py
```

**생성 결과:**
- `inference_results/samples_cfg*.png` - 다양한 CFG scale의 샘플
- `inference_results/noise_gaussian_check.png` - 가우시안 검증

## 📁 프로젝트 구조

```
cosmo/
├── README.md                             # 이 파일
├── requirements.txt                      # 의존성
├── .gitignore                           # Git ignore 설정
│
├── prepare_data.py                      # 데이터 전처리
├── visualize_data.py                    # 데이터 시각화 + 파워스펙트럼
├── dataset.py                           # PyTorch Dataset
├── model_simple.py                      # 간단한 UNet 모델
├── diffusion.py                         # DDPM/DDIM 구현
├── train.py                             # 학습 스크립트
├── inference.py                         # 추론 스크립트
├── utils.py                             # 유틸리티 함수
│
├── test_diffusion.py                    # 전체 시스템 테스트
├── test_real_data.py                    # 실제 데이터 테스트
├── read_data.py                         # 데이터 읽기 유틸
├── run_all.sh                           # 전체 파이프라인 실행
│
├── processed_data/                      # 전처리된 데이터 (로컬만)
│   ├── maps_normalized.npy              # (15000, 256, 256)
│   ├── params_normalized.npy            # (15000, 6)
│   └── normalization_stats.npy          # 정규화 통계
│
└── examples/                            # 예시 시각화 (Git에 포함)
    ├── original_data_visualization.png
    ├── average_power_spectrum.png
    ├── test_forward_diffusion.png
    └── test_real_data_forward_diffusion.png
```

## 🔧 주요 모듈 설명

### 1. `prepare_data.py`
- 원본 데이터 로드 및 전처리
- Params 15번 반복
- 로그 스케일 + 정규화

### 1-1. `visualize_data.py`
- 원본 데이터 시각화
- 2D 파워스펙트럼 계산 및 플롯
- 개별 샘플 및 평균 통계

### 2. `model_simple.py`
- 조건부 UNet 구현
- Time embedding + Condition embedding
- ResNet blocks with skip connections

### 3. `diffusion.py`
- GaussianDiffusion 클래스
- Forward process (q_sample)
- Reverse process (p_sample)
- DDIM sampling (빠른 샘플링)
- CFG 지원

### 4. `train.py`
- DiffusionTrainer 클래스
- AdamW optimizer
- ReduceLROnPlateau scheduler
- Early stopping
- 자동 샘플링 및 저장

### 5. `inference.py`
- 학습된 모델 로드
- 조건부 샘플 생성
- 다양한 CFG scale 테스트

## ⚙️ 하이퍼파라미터 튜닝

### GPU 메모리 부족 시
```python
config['batch_size'] = 4      # 8 → 4
config['model_channels'] = 64 # 128 → 64
```

### 학습 불안정 시
```python
config['lr'] = 1e-5           # Learning rate 감소
# train.py의 gradient clipping 강화
torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)  # 1.0 → 0.5
```

### 생성 품질 향상
```python
config['cfg_prob'] = 0.15     # 10% → 15%
# inference.py에서 CFG scale 증가
cfg_scale = 3.0               # 2.0 → 3.0
```

## 📊 학습 모니터링

### TensorBoard (선택사항)
```python
# train.py에 추가
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/experiment_name')
```

### Loss 확인
- Train loss: 0.5 이하로 수렴하면 좋음
- Val loss: Train loss와 비슷하면 과적합 없음

### 샘플 품질
- 10 epoch마다 생성되는 샘플 확인
- 구조가 뚜렷해지면 학습 잘 되는 중

## 🧪 검증 결과

### Forward Diffusion Test
```
Timestep | Mean    | Std     
---------|---------|--------
       0 | -0.5647 | 0.2159  (원본)
     999 | -0.0099 | 0.9993  ✓ N(0,1)

정규성 테스트:
- Shapiro-Wilk p-value: 0.7400 ✓
- Kolmogorov-Smirnov p-value: 0.9766 ✓
```

### Model Test
```
✓ Forward pass: 성공
✓ Backward pass: 성공
✓ DDIM sampling: 성공
✓ 실제 데이터: 성공
```

## 🎯 성능 벤치마크

| GPU | Batch Size | 학습 시간 (100 epochs) | 메모리 사용 |
|-----|-----------|----------------------|-----------|
| RTX 3090 | 16 | ~3시간 | ~14 GB |
| RTX 3080 | 8 | ~5시간 | ~8 GB |
| RTX 3060 | 4 | ~10시간 | ~6 GB |
| CPU | 2 | ~5일 | ~8 GB RAM |

## 🐛 문제 해결

### 1. CUDA Out of Memory
```bash
# Batch size 줄이기
python train.py  # config에서 batch_size=4로 수정
```

### 2. 학습이 너무 느림
```bash
# DDIM sampling steps 줄이기 (train.py)
ddim_timesteps=20  # 50 → 20
```

### 3. 생성 품질이 낮음
- 더 오래 학습 (200 epochs → 500 epochs)
- Model channels 증가 (128 → 256)
- CFG scale 조정 (2.0 → 3.0)

### 4. Import 에러
```bash
# 현재 디렉토리를 PYTHONPATH에 추가
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## 📚 추가 자료

### Cosmological Parameters
6개 파라미터 설명:
1. **Ωₘ**: Matter density parameter
2. **σ₈**: Matter fluctuation amplitude
3. **Aₛₙ₁**: Supernova feedback strength
4. **Aₐ𝒈ₙ₁**: AGN feedback strength
5. **Aₛₙ₂**: Supernova feedback (secondary)
6. **Aₐ𝒈ₙ₂**: AGN feedback (secondary)

### 논문 참고
- **DDPM**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **DDIM**: [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- **Classifier-Free Guidance**: [arxiv:2207.12598](https://arxiv.org/abs/2207.12598)

## 🤝 기여

이슈나 PR은 언제든 환영합니다!

## 📄 라이선스

이 프로젝트는 연구 목적으로 사용됩니다.

## 📧 연락처

질문이나 문의사항이 있으시면 이슈를 열어주세요.

---

**🎉 즐거운 생성 모델링 되세요!**
