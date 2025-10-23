# Vision Transformer (ViT) 기반 디퓨전 모델

기존 UNet 모델에 추가로 Vision Transformer 기반의 디퓨전 모델을 구현했습니다.

## 🌟 특징

- ✅ **Transformer 아키텍처**: Self-Attention 기반의 강력한 표현력
- ✅ **AdaLN (Adaptive Layer Normalization)**: Time과 Condition을 효과적으로 통합
- ✅ **3가지 모델 크기**: Small, Base, Large
- ✅ **기존 디퓨전 코드 호환**: `diffusion.py`와 완벽 호환

## 📁 새로 추가된 파일

```
COSMO/
├── model_vit.py          # ViT 모델 구현
├── train_vit.py          # ViT 학습 스크립트
└── README_VIT.md         # 이 파일
```

## 🎯 모델 비교

### UNet vs ViT

| 특성 | UNet (기존) | ViT (새) |
|------|------------|----------|
| 아키텍처 | Convolutional | Transformer |
| Inductive Bias | 강함 (locality) | 약함 (global) |
| 파라미터 수 | 적음 | 많음 |
| 학습 속도 | 빠름 | 느림 |
| 데이터 효율성 | 높음 | 낮음 (많은 데이터 필요) |
| 메모리 사용 | 적음 | 많음 |

### ViT 모델 크기 비교

| 모델 | 파라미터 | Embed Dim | Depth | Heads | 추천 사용 |
|------|---------|-----------|-------|-------|----------|
| DiTViT-Small | ~15M | 384 | 6 | 6 | 빠른 실험 |
| DiTViT-Base | ~116M | 768 | 12 | 12 | 균형잡힌 성능 |
| DiTViT-Large | ~407M | 1024 | 24 | 16 | 최고 성능 |

## 🚀 사용법

### 1. 모델 테스트

```bash
python model_vit.py
```

출력 예시:
```
================================================================================
Vision Transformer Models Test
================================================================================

1. DiTViT-Small
Parameters: 14,937,472
✓ Test passed!

2. DiTViT-Base
Parameters: 115,772,416
✓ Test passed!

3. DiTViT-Large
Parameters: 407,016,704
✓ Test passed!
```

### 2. ViT 모델 학습

```bash
python train_vit.py
```

**설정 변경** (`train_vit.py`의 `config` 수정):

```python
config = {
    'batch_size': 4,          # ViT는 메모리 많이 사용
    'num_epochs': 200,        
    'lr': 1e-4,              
    'weight_decay': 1e-4,    
    'model_size': 'small',    # 🔥 'small', 'base', 'large'
    'timesteps': 1000,       
    'cfg_prob': 0.1,         
    'train_split': 0.9,      
}
```

### 3. Python 코드에서 직접 사용

```python
from model_vit import DiTViTSmall, DiTViTBase, DiTViTLarge
import torch

# 모델 생성 (원하는 크기 선택)
model = DiTViTSmall()  # 또는 DiTViTBase(), DiTViTLarge()

# Forward pass
x = torch.randn(2, 1, 256, 256)  # (batch, channel, height, width)
t = torch.randint(0, 1000, (2,))  # timestep
cond = torch.randn(2, 6)          # cosmological parameters

output = model(x, t, cond)
print(output.shape)  # torch.Size([2, 1, 256, 256])
```

### 4. 커스텀 ViT 만들기

```python
from model_vit import DiTViT

# 완전히 커스텀 설정
model = DiTViT(
    img_size=256,           # 이미지 크기
    patch_size=16,          # 패치 크기 (8, 16, 32 중 선택)
    in_channels=1,          # 입력 채널
    out_channels=1,         # 출력 채널
    cond_dim=6,             # 조건 파라미터 개수
    embed_dim=512,          # Embedding 차원
    depth=8,                # Transformer block 개수
    num_heads=8,            # Attention head 개수
    mlp_ratio=4.0,          # MLP 확장 비율
    dropout=0.1,            # Dropout 비율
)
```

## ⚙️ 하이퍼파라미터 가이드

### GPU 메모리에 따른 설정

**RTX 3090 (24GB):**
```python
config['model_size'] = 'base'
config['batch_size'] = 4
```

**RTX 3080 (10GB):**
```python
config['model_size'] = 'small'
config['batch_size'] = 2
```

**RTX 3060 (12GB):**
```python
config['model_size'] = 'small'
config['batch_size'] = 3
```

### 패치 크기 선택

```python
patch_size = 8   # 많은 패치 → 더 세밀, 더 느림, 메모리 많이 사용
patch_size = 16  # 기본값 (균형)
patch_size = 32  # 적은 패치 → 빠름, 메모리 적게 사용, 덜 세밀
```

**256x256 이미지 기준 패치 개수:**
- Patch 8: 1024개 패치
- Patch 16: 256개 패치 (기본)
- Patch 32: 64개 패치

## 🔬 아키텍처 세부 사항

### 1. Patch Embedding
```
이미지 (1, 256, 256) 
  → Conv2d (patch_size x patch_size 커널) 
  → Flatten
  → (N_patches, embed_dim)
```

### 2. Positional Embedding
```
Learnable positional embeddings
- 각 패치의 위치 정보 학습
```

### 3. Transformer Blocks
```
for each block:
    x = x + MultiHeadSelfAttention(LayerNorm(x))
    x = x + MLP(LayerNorm(x))
    + Time & Condition modulation (AdaLN)
```

### 4. Unpatchify
```
(N_patches, patch_size^2 * channels)
  → Reshape & Rearrange
  → (1, 256, 256)
```

## 📊 성능 벤치마크 (예상)

### 학습 시간 (100 epochs)

| Model | GPU | Batch Size | 예상 시간 | 메모리 |
|-------|-----|-----------|----------|--------|
| DiTViT-Small | RTX 3090 | 4 | ~6시간 | ~18 GB |
| DiTViT-Base | RTX 3090 | 2 | ~12시간 | ~20 GB |
| DiTViT-Large | A100 40GB | 2 | ~24시간 | ~35 GB |

### UNet vs ViT 비교

| Metric | UNet-128 | DiTViT-Small | DiTViT-Base |
|--------|----------|--------------|-------------|
| Parameters | ~10M | ~15M | ~116M |
| Training Speed | 1x | 0.6x | 0.3x |
| Memory | 1x | 1.5x | 2.5x |
| Performance | Baseline | Similar | Better |

## 💡 사용 팁

### 1. 빠른 실험
- **DiTViT-Small** 사용
- `batch_size=4`, `patch_size=16`
- 50 epochs 정도로 먼저 테스트

### 2. 최고 성능
- **DiTViT-Base** 또는 **Large** 사용
- 충분히 긴 학습 (200+ epochs)
- Learning rate warmup 추가 권장

### 3. 메모리 부족 시
- `patch_size` 증가 (16 → 32)
- `batch_size` 감소
- Gradient checkpointing 활성화 (구현 필요)

### 4. 수렴이 느릴 때
- Learning rate warmup 추가
- 더 작은 `patch_size` 사용
- Data augmentation 추가

## 🔄 기존 UNet과 비교 실험

두 모델을 동시에 학습하고 비교하려면:

```bash
# Terminal 1: UNet 학습
python train.py

# Terminal 2: ViT 학습
python train_vit.py
```

출력 디렉토리:
- UNet: `outputs/`
- ViT: `outputs_vit/`

## 📚 참고 논문

1. **Vision Transformer (ViT)**
   - [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)

2. **Diffusion Transformer (DiT)**
   - [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)

3. **Adaptive Layer Normalization**
   - [Understanding and Improving Layer Normalization](https://arxiv.org/abs/1911.07013)

## 🐛 문제 해결

### 1. CUDA Out of Memory
```python
# train_vit.py에서 수정
config['batch_size'] = 2  # 또는 1
config['model_size'] = 'small'

# 또는 model_vit.py에서 patch_size 증가
DiTViT(patch_size=32)  # 메모리 75% 감소
```

### 2. 학습이 너무 느림
```python
# 더 작은 모델 사용
config['model_size'] = 'small'

# 패치 크기 증가
DiTViT(patch_size=32)  # 속도 4배 향상
```

### 3. NaN Loss 발생
```python
# Learning rate 감소
config['lr'] = 5e-5  # 1e-4 → 5e-5

# Gradient clipping 강화
# train_vit.py의 clip_grad_norm_ 값 감소
torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
```

### 4. 수렴이 안됨
- 더 긴 학습 필요 (ViT는 UNet보다 느리게 수렴)
- Learning rate warmup 추가 권장
- 더 많은 데이터로 학습

## 🎯 추천 사용 시나리오

### UNet을 사용하세요:
- ✅ 빠른 프로토타이핑 필요
- ✅ 제한된 GPU 메모리
- ✅ 작은 데이터셋
- ✅ 검증된 안정적인 결과 필요

### ViT를 사용하세요:
- ✅ 최고 성능이 필요
- ✅ 충분한 GPU 메모리와 시간
- ✅ 큰 데이터셋
- ✅ Global dependencies가 중요
- ✅ 최신 아키텍처 실험

---

**🎉 즐거운 실험 되세요!**

