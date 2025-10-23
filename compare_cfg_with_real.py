"""
학습된 모델로 CFG scale 비교 + 실제 이미지 함께 보기
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


def load_model(checkpoint_path, device='cuda'):
    """체크포인트에서 모델 로드"""
    # 모델 생성 (학습 시 설정과 동일하게)
    model = UNet(
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=128,
        channel_mults=(1, 2, 4, 8),
    ).to(device)
    
    # 체크포인트 로드
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded from: {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


def denormalize_map(normalized_map, stats):
    """정규화된 맵을 원래 스케일로 복원
    
    정규화 과정 (prepare_data.py):
    1. maps_log = np.log10(maps + 1e-10)
    2. maps_normalized = 2 * (maps_log - maps_min) / (maps_max - maps_min) - 1
    
    역변환:
    1. maps_log = (maps_normalized + 1) / 2 * (maps_max - maps_min) + maps_min
    2. maps = 10^maps_log - 1e-10
    """
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    
    # Step 1: [-1, 1] → log scale
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    
    # Step 2: log scale → original
    maps_original = np.power(10, maps_log) - 1e-10
    
    return maps_original


def generate_samples_with_different_cfg(model, diffusion, condition, cfg_scales, device='cuda'):
    """같은 조건으로 다양한 CFG scale로 생성"""
    samples = {}
    
    for cfg_scale in tqdm(cfg_scales, desc='Generating samples'):
        with torch.no_grad():
            sample = diffusion.ddim_sample(
                model,
                shape=(1, 1, 256, 256),
                cond=condition.unsqueeze(0).to(device),
                ddim_timesteps=50,
                cfg_scale=cfg_scale,
                progress=False
            )
        samples[cfg_scale] = sample[0, 0].cpu().numpy()
    
    return samples


def save_samples_npz(real_image, generated_samples, condition, cfg_scales, save_path, stats):
    """샘플들을 npz 파일로 저장 (정규화 버전 + 원본 스케일 버전)"""
    # 원본 스케일로 복원
    real_image_original = denormalize_map(real_image, stats)
    
    # 저장할 데이터 구성
    data_to_save = {
        # 정규화된 버전
        'real_image_normalized': real_image,
        'condition': condition.cpu().numpy(),
        'cfg_scales': np.array(cfg_scales),
        'param_names': np.array(['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']),
        
        # 원본 스케일 버전
        'real_image_original': real_image_original,
    }
    
    # 각 CFG scale별 생성 이미지 저장 (정규화 + 원본)
    for cfg_scale in cfg_scales:
        # 정규화된 버전
        key_normalized = f'generated_cfg_{cfg_scale}_normalized'
        data_to_save[key_normalized] = generated_samples[cfg_scale]
        
        # 원본 스케일 버전
        key_original = f'generated_cfg_{cfg_scale}_original'
        data_to_save[key_original] = denormalize_map(generated_samples[cfg_scale], stats)
    
    # npz 파일로 저장
    np.savez_compressed(save_path, **data_to_save)
    print(f"✓ Saved NPZ: {save_path}")
    print(f"  - Normalized + Original scale versions included")


def normalized_to_log_scale(normalized_value, stats):
    """정규화된 값을 log scale 값으로 변환"""
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    return (normalized_value + 1) / 2 * (maps_max - maps_min) + maps_min


def plot_cfg_comparison(real_image, generated_samples, condition, cfg_scales, save_path, stats):
    """실제 이미지 + CFG별 생성 이미지 비교 (colorbar만 log scale)"""
    n_samples = len(cfg_scales) + 1  # +1 for real image
    
    fig, axes = plt.subplots(1, n_samples, figsize=(n_samples * 4, 4.5))
    
    # 실제 이미지
    im0 = axes[0].imshow(real_image, cmap='viridis', vmin=real_image.min(), vmax=real_image.max())
    axes[0].set_title('Real Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Colorbar with log scale labels
    cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046)
    cbar0.set_label('log$_{10}$(Density)', rotation=270, labelpad=20)
    # Colorbar tick을 log scale로 변환
    norm_ticks = cbar0.get_ticks()
    log_ticks = [normalized_to_log_scale(t, stats) for t in norm_ticks]
    cbar0.set_ticklabels([f'{t:.1f}' for t in log_ticks])
    
    # 생성된 이미지들
    for i, cfg_scale in enumerate(cfg_scales, 1):
        generated = generated_samples[cfg_scale]
        im = axes[i].imshow(generated, cmap='viridis', vmin=real_image.min(), vmax=real_image.max())
        axes[i].set_title(f'CFG={cfg_scale}', fontsize=14, fontweight='bold')
        axes[i].axis('off')
        
        # Colorbar with log scale labels
        cbar = plt.colorbar(im, ax=axes[i], fraction=0.046)
        cbar.set_label('log$_{10}$(Density)', rotation=270, labelpad=20)
        norm_ticks = cbar.get_ticks()
        log_ticks = [normalized_to_log_scale(t, stats) for t in norm_ticks]
        cbar.set_ticklabels([f'{t:.1f}' for t in log_ticks])
    
    # 조건 파라미터 정보
    param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
    param_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, condition.cpu().numpy())])
    fig.suptitle(f'CFG Scale Comparison\nCondition: [{param_str}]', 
                 fontsize=12, y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved PNG: {save_path}")


def plot_detailed_comparison(real_image, generated_samples, condition, cfg_scales, save_path, stats):
    """더 자세한 비교 (차이 맵 포함) - colorbar만 log scale"""
    n_cfg = len(cfg_scales)
    
    fig = plt.figure(figsize=(20, 4 * n_cfg))
    gs = fig.add_gridspec(n_cfg, 5, hspace=0.3, wspace=0.3)
    
    for i, cfg_scale in enumerate(cfg_scales):
        generated = generated_samples[cfg_scale]
        diff = generated - real_image
        
        # 실제 이미지
        ax1 = fig.add_subplot(gs[i, 0])
        im1 = ax1.imshow(real_image, cmap='viridis')
        ax1.set_title('Real Image' if i == 0 else '', fontsize=12)
        ax1.axis('off')
        cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046)
        cbar1.set_label('log$_{10}$(Density)', rotation=270, labelpad=15, fontsize=9)
        norm_ticks1 = cbar1.get_ticks()
        log_ticks1 = [normalized_to_log_scale(t, stats) for t in norm_ticks1]
        cbar1.set_ticklabels([f'{t:.1f}' for t in log_ticks1])
        
        # 생성된 이미지
        ax2 = fig.add_subplot(gs[i, 1])
        im2 = ax2.imshow(generated, cmap='viridis')
        ax2.set_title(f'Generated (CFG={cfg_scale})', fontsize=12, fontweight='bold')
        ax2.axis('off')
        cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046)
        cbar2.set_label('log$_{10}$(Density)', rotation=270, labelpad=15, fontsize=9)
        norm_ticks2 = cbar2.get_ticks()
        log_ticks2 = [normalized_to_log_scale(t, stats) for t in norm_ticks2]
        cbar2.set_ticklabels([f'{t:.1f}' for t in log_ticks2])
        
        # 차이 맵
        ax3 = fig.add_subplot(gs[i, 2])
        im3 = ax3.imshow(diff, cmap='RdBu_r', vmin=-np.abs(diff).max(), vmax=np.abs(diff).max())
        ax3.set_title('Difference', fontsize=12)
        ax3.axis('off')
        plt.colorbar(im3, ax=ax3, fraction=0.046)
        
        # 절대 차이 맵
        ax4 = fig.add_subplot(gs[i, 3])
        im4 = ax4.imshow(np.abs(diff), cmap='hot')
        ax4.set_title('Abs Difference', fontsize=12)
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046)
        
        # 통계
        ax5 = fig.add_subplot(gs[i, 4])
        ax5.axis('off')
        
        mse = np.mean((generated - real_image) ** 2)
        mae = np.mean(np.abs(generated - real_image))
        corr = np.corrcoef(real_image.flatten(), generated.flatten())[0, 1]
        
        stats_text = f"""CFG Scale: {cfg_scale}
        
MSE: {mse:.4f}
MAE: {mae:.4f}
Correlation: {corr:.4f}

Real:
  Mean: {real_image.mean():.4f}
  Std: {real_image.std():.4f}
  Min: {real_image.min():.4f}
  Max: {real_image.max():.4f}

Generated:
  Mean: {generated.mean():.4f}
  Std: {generated.std():.4f}
  Min: {generated.min():.4f}
  Max: {generated.max():.4f}"""
        
        ax5.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 조건 정보
    param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
    param_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, condition.cpu().numpy())])
    fig.suptitle(f'Detailed CFG Comparison\nCondition: [{param_str}]', fontsize=14, y=0.995)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로 설정
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/04_cfg_comparison")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 데이터 로드
    print("Loading data...")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    stats_path = data_dir / "normalization_stats.npy"
    
    _, val_loader = create_dataloaders(
        maps_path=str(maps_path),
        params_path=str(params_path),
        batch_size=32,
        train_split=0.9,
        num_workers=0
    )
    
    # 정규화 통계 로드
    stats = np.load(stats_path, allow_pickle=True).item()
    
    # 모델 로드
    print("\nLoading model...")
    model = load_model(checkpoint_path, device)
    
    # 디퓨전 설정
    diffusion = GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    # CFG scales 설정
    cfg_scales = [1.0, 1.5, 2.0, 2.5, 3.0]
    
    print(f"\nCFG scales to test: {cfg_scales}")
    print(f"Output directory: {output_dir}\n")
    
    # 여러 샘플로 테스트
    images, params = next(iter(val_loader))
    
    num_samples = min(5, len(images))  # 최대 5개 샘플
    
    for idx in range(num_samples):
        print(f"\n{'='*80}")
        print(f"Sample {idx + 1}/{num_samples}")
        print(f"{'='*80}")
        
        real_image = images[idx, 0].numpy()
        condition = params[idx]
        
        # 다양한 CFG로 생성
        print("\nGenerating samples with different CFG scales...")
        generated_samples = generate_samples_with_different_cfg(
            model, diffusion, condition, cfg_scales, device
        )
        
        # NPZ 파일 저장 (가장 먼저)
        print("\nSaving NPZ file...")
        save_samples_npz(
            real_image,
            generated_samples,
            condition,
            cfg_scales,
            output_dir / f'sample_{idx:02d}.npz',
            stats  # 정규화 통계 전달
        )
        
        # 간단한 비교 플롯 (colorbar는 log scale)
        print("Creating comparison plot...")
        plot_cfg_comparison(
            real_image,
            generated_samples,
            condition,
            cfg_scales,
            output_dir / f'cfg_comparison_sample_{idx:02d}.png',
            stats  # 정규화 통계 전달
        )
        
        # 자세한 비교 플롯 (colorbar는 log scale)
        print("Creating detailed comparison plot...")
        plot_detailed_comparison(
            real_image,
            generated_samples,
            condition,
            cfg_scales,
            output_dir / f'cfg_detailed_sample_{idx:02d}.png',
            stats  # 정규화 통계 전달
        )
    
    # README 파일 생성
    readme_path = output_dir / "README.md"
    readme_content = f"""# CFG Scale Comparison

## 설명

같은 조건(cosmological parameters)에 대해 다양한 CFG (Classifier-Free Guidance) scale로 생성한 이미지를 실제 이미지와 비교합니다.

## CFG Scales

- **CFG = 1.0**: Unconditional + Conditional (기본)
- **CFG = 1.5**: 약간의 조건 강조
- **CFG = 2.0**: 적당한 조건 강조 (권장)
- **CFG = 2.5**: 강한 조건 강조
- **CFG = 3.0**: 매우 강한 조건 강조

## 파일 설명

### NPZ 데이터 파일
- `sample_XX.npz`: 모든 데이터가 담긴 numpy 압축 파일
  - **메타 정보:**
    - `condition`: Cosmological parameters (6,) - 정규화된 값
    - `cfg_scales`: 사용된 CFG scale 리스트
    - `param_names`: 파라미터 이름들
  - **정규화된 버전 ([-1, 1] 범위):**
    - `real_image_normalized`: 실제 이미지
    - `generated_cfg_X.X_normalized`: 생성 이미지들
  - **원본 스케일 버전 (물리적 단위):**
    - `real_image_original`: 실제 이미지
    - `generated_cfg_X.X_original`: 생성 이미지들

### 간단한 비교
- `cfg_comparison_sample_XX.png`: 실제 이미지 + 다양한 CFG scale 생성 이미지 나란히 비교
  - ⚠️ **주의**: 그림은 정규화된 데이터로 표시되지만, colorbar 숫자는 log₁₀(Density) 값입니다

### 자세한 비교
- `cfg_detailed_sample_XX.png`: 
  - 실제 이미지
  - 생성된 이미지 (각 CFG scale별)
  - 차이 맵 (Difference)
  - 절대 차이 맵 (Absolute Difference)
  - 통계 (MSE, MAE, Correlation 등)
  - ⚠️ **주의**: 그림은 정규화된 데이터로 표시되지만, colorbar 숫자는 log₁₀(Density) 값입니다

## NPZ 파일 사용법

```python
import numpy as np

# 데이터 로드
data = np.load('sample_00.npz')

# 확인
print(data.files)  # 저장된 키들 확인

# 정규화된 버전 (학습/모델에서 사용)
real_normalized = data['real_image_normalized']
gen_normalized = data['generated_cfg_2.0_normalized']

# 원본 스케일 버전 (물리적 분석용)
real_original = data['real_image_original']
gen_original = data['generated_cfg_2.0_original']

# 조건 파라미터
condition = data['condition']
print(f"Parameters: {{data['param_names']}}")
print(f"Values: {{condition}}")

# 비교
print(f"Normalized range: [{{real_normalized.min():.3f}}, {{real_normalized.max():.3f}}]")
print(f"Original range: [{{real_original.min():.2e}}, {{real_original.max():.2e}}]")
```

## 관찰 포인트

1. **CFG가 낮을수록**: 더 다양한 생성, 조건 제어 약함
2. **CFG가 높을수록**: 조건에 더 충실, 다양성 감소
3. **CFG = 2.0**: 일반적으로 균형잡힌 선택

## 생성 정보

- Model: outputs_backup/checkpoint_best.pt
- Samples: {num_samples}개
- DDIM steps: 50
"""
    
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print("\n" + "=" * 80)
    print("완료!")
    print("=" * 80)
    print(f"총 {num_samples}개 샘플 생성")
    print(f"출력 디렉토리: {output_dir}")
    print(f"- 간단한 비교: cfg_comparison_sample_XX.png")
    print(f"- 자세한 비교: cfg_detailed_sample_XX.png")
    print("=" * 80)


if __name__ == "__main__":
    main()

