# UNet Variants - 다양한 UNet 실험

기존 `model_simple.py`와 `train.py`는 건드리지 않고, 새로운 UNet 변형들을 실험할 수 있습니다.

## 🌟 새로운 기능

### 1️⃣ **다양한 조건 주입 방식** (Conditioning Modes)

| 방식 | 설명 | 장점 | 단점 |
|------|------|------|------|
| **additive** | 단순 덧셈 (기존 방식) | 빠름, 안정적 | 표현력 제한적 |
| **concat** | 채널 방향으로 연결 | 직관적 | 메모리 더 사용 |
| **film** | Feature-wise Linear Modulation | 강력한 조절 능력 | 약간 느림 |
| **cross_attn** | Cross-Attention | 가장 강력 | 가장 느림, 메모리 많이 사용 |

### 2️⃣ **두 가지 모델 타입**

#### CompactUNet (작고 빠른 모델)
- 파라미터: ~9M (기존 ~37M보다 작음)
- 3단계 구조 (1, 2, 4)
- 빠른 실험에 적합

#### AttentionUNet (성능 중심 모델)
- Self-Attention 추가
- 더 강력한 표현력
- 약간 느리지만 성능 향상

### 3️⃣ **매 에폭 샘플 생성**
- `sample_every=1`로 설정하면 매 에폭마다 샘플 확인 가능!

## 📁 파일 구조

```
COSMO/
├── model_unet_variants.py       # 새로운 UNet 변형들
├── train_unet_variants.py       # 새로운 학습 스크립트
├── README_UNET_VARIANTS.md      # 이 파일
│
├── model_simple.py              # 기존 모델 (건드리지 않음)
├── train.py                     # 기존 학습 (건드리지 않음)
│
└── outputs_unet_variants/       # 새로운 출력 디렉토리
    ├── compact_film_ch64/       # 실험별로 폴더 자동 생성
    ├── compact_cross_attn_ch64/
    └── attention_film_ch64/
```

## 🚀 사용법

### 1. 모델 테스트

```bash
python model_unet_variants.py
```

출력:
```
================================================================================
UNet Variants Test
================================================================================

1. CompactUNet - 다양한 조건 주입 방식
  Conditioning: additive
  Parameters: 9,064,711
  ✓ Test passed!

  Conditioning: concat
  Parameters: 9,119,149
  ✓ Test passed!

  Conditioning: film
  Parameters: 9,072,775
  ✓ Test passed!

  Conditioning: cross_attn
  Parameters: 9,550,215
  ✓ Test passed!

2. AttentionUNet
  Parameters: 10,070,535
  ✓ Test passed!
```

### 2. 학습 실행

`train_unet_variants.py`의 `config` 수정:

```python
config = {
    # 모델 선택
    'model_type': 'compact',  # 🔥 'compact' 또는 'attention'
    
    # 모델 크기
    'base_channels': 64,  # 🔥 32, 64, 128
    'channel_mults': (1, 2, 4),  # 🔥 (1, 2, 4) 또는 (1, 2, 4, 8)
    
    # 조건 주입 방식
    'conditioning_mode': 'film',  # 🔥 'additive', 'concat', 'film', 'cross_attn'
    
    # 학습 설정
    'batch_size': 16,
    'num_epochs': 200,
    
    # 샘플링
    'sample_every': 1,  # 🔥 매 에폭마다!
}
```

실행:
```bash
python train_unet_variants.py
```

### 3. Python 코드에서 직접 사용

```python
from model_unet_variants import CompactUNet, AttentionUNet

# 옵션 1: CompactUNet with FiLM conditioning
model = CompactUNet(
    base_channels=64,
    channel_mults=(1, 2, 4),
    conditioning_mode='film'
)

# 옵션 2: AttentionUNet with Cross-Attention conditioning
model = AttentionUNet(
    base_channels=64,
    channel_mults=(1, 2, 4),
    conditioning_mode='cross_attn',
    attention_levels=(False, False, True)  # 마지막 레벨만 attention
)

# Forward pass
import torch
x = torch.randn(2, 1, 256, 256)
t = torch.randint(0, 1000, (2,))
cond = torch.randn(2, 6)

output = model(x, t, cond)
```

## 🧪 추천 실험 순서

### 실험 1: 작은 모델로 빠른 테스트 (30분)
```python
config = {
    'model_type': 'compact',
    'base_channels': 32,
    'channel_mults': (1, 2, 4),
    'conditioning_mode': 'additive',
    'batch_size': 32,
    'num_epochs': 10,
    'sample_every': 1,
}
```

### 실험 2: 다양한 조건 주입 방식 비교
```python
# 각각 실행해서 비교
for mode in ['additive', 'concat', 'film', 'cross_attn']:
    config['conditioning_mode'] = mode
    # 학습 실행
```

### 실험 3: FiLM with Attention (권장)
```python
config = {
    'model_type': 'attention',
    'base_channels': 64,
    'channel_mults': (1, 2, 4),
    'conditioning_mode': 'film',
    'attention_levels': (False, False, True),
    'batch_size': 16,
    'num_epochs': 200,
}
```

### 실험 4: 최고 성능 (느림)
```python
config = {
    'model_type': 'attention',
    'base_channels': 128,
    'channel_mults': (1, 2, 4, 8),
    'conditioning_mode': 'cross_attn',
    'attention_levels': (False, False, True, True),
    'batch_size': 8,
    'num_epochs': 300,
}
```

## 📊 모델 비교

### 파라미터 수

| 모델 | base_ch | channel_mults | cond_mode | Parameters |
|------|---------|--------------|-----------|------------|
| **Original UNet** | 128 | (1,2,4,8) | additive | ~146M |
| CompactUNet | 64 | (1,2,4) | additive | ~9.1M |
| CompactUNet | 64 | (1,2,4) | film | ~9.1M |
| CompactUNet | 64 | (1,2,4) | cross_attn | ~9.6M |
| AttentionUNet | 64 | (1,2,4) | film | ~10.1M |
| CompactUNet | 32 | (1,2,4) | film | ~2.3M |

### 속도 비교 (예상, RTX 3090 기준)

| 모델 | 학습 시간 (100 epochs) | 추론 시간 |
|------|----------------------|----------|
| Original UNet-128 | ~5시간 | 100ms |
| CompactUNet-64 | ~2시간 | 50ms |
| CompactUNet-32 | ~1시간 | 30ms |
| AttentionUNet-64 | ~3시간 | 80ms |

## 🎯 조건 주입 방식 선택 가이드

### Additive (덧셈)
```python
conditioning_mode='additive'
```
**언제 사용:** 빠른 실험, 안정적인 학습이 중요할 때
**장점:** 빠르고 안정적
**단점:** 조건 제어력이 약함

### Concat (연결)
```python
conditioning_mode='concat'
```
**언제 사용:** 조건 정보를 명시적으로 유지하고 싶을 때
**장점:** 직관적, 조건 정보 보존
**단점:** 메모리 약간 더 사용

### FiLM (추천! ⭐)
```python
conditioning_mode='film'
```
**언제 사용:** 대부분의 경우 (균형잡힌 선택)
**장점:** 강력한 조건 제어, 안정적
**단점:** 거의 없음

### Cross-Attention
```python
conditioning_mode='cross_attn'
```
**언제 사용:** 최고 성능이 필요하고 시간/메모리 여유가 있을 때
**장점:** 가장 강력한 표현력
**단점:** 느리고 메모리 많이 사용

## 📈 샘플 확인 방법

매 에폭마다 생성되는 샘플:
```
outputs_unet_variants/compact_film_ch64/
├── samples_epoch_0001.png  # 에폭 1
├── samples_epoch_0002.png  # 에폭 2
├── samples_epoch_0003.png  # 에폭 3
...
```

학습 진행 확인:
```
outputs_unet_variants/compact_film_ch64/
├── training_history.png     # Loss 그래프
├── checkpoint_best.pt       # 최고 성능 모델
└── checkpoint_last.pt       # 마지막 체크포인트
```

## 🔧 자주 하는 질문

### Q1: 어떤 설정이 가장 좋나요?
**A:** 빠른 실험 + 좋은 성능을 원하면:
```python
model_type='compact'
base_channels=64
conditioning_mode='film'
```

### Q2: 메모리가 부족해요!
**A:** 다음 순서로 시도:
1. `batch_size` 줄이기 (16 → 8 → 4)
2. `base_channels` 줄이기 (64 → 32)
3. `channel_mults` 줄이기 ((1,2,4,8) → (1,2,4))

### Q3: 학습이 너무 느려요!
**A:** 
```python
base_channels=32
channel_mults=(1, 2, 4)
conditioning_mode='additive'  # 가장 빠름
```

### Q4: 조건이 잘 안 먹히는 것 같아요!
**A:** 
```python
conditioning_mode='film'  # 또는 'cross_attn'
cfg_prob=0.15  # CFG 확률 증가 (0.1 → 0.15)
```

### Q5: 여러 실험을 동시에 돌리고 싶어요!
**A:** 각 실험마다 다른 설정으로 실행하면 자동으로 다른 폴더에 저장됩니다:
```bash
# Terminal 1
# config에서 model_type='compact', conditioning_mode='film'
python train_unet_variants.py

# Terminal 2
# config에서 model_type='compact', conditioning_mode='cross_attn'
python train_unet_variants.py

# 각각 outputs_unet_variants/compact_film_ch64/ 와
#       outputs_unet_variants/compact_cross_attn_ch64/ 에 저장됨
```

## 💡 팁

1. **매 에폭 샘플 보기**: `sample_every=1`로 설정하면 학습 진행 상황을 실시간으로 확인 가능

2. **실험 이름 자동 생성**: 모델 타입과 설정에 따라 출력 폴더가 자동으로 생성되므로 여러 실험을 쉽게 관리

3. **빠른 프로토타이핑**: CompactUNet-32로 10 에폭만 돌려서 코드가 잘 도는지 확인

4. **최종 실험**: FiLM + Attention 조합이 일반적으로 가장 좋은 결과

---

**🎉 다양한 실험 즐기세요!**

