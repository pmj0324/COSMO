"""
파워 스펙트럼 분석: Real vs CFG별 생성 이미지
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import torch

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


def compute_2d_power_spectrum(image):
    """2D 파워 스펙트럼 계산"""
    # FFT
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    
    # Power spectrum
    power = np.abs(fft_shift) ** 2
    
    return power


def radial_profile(power_2d):
    """2D 파워 스펙트럼을 radial average로 1D로 변환"""
    h, w = power_2d.shape
    center_y, center_x = h // 2, w // 2
    
    # 각 픽셀의 중심으로부터의 거리 계산
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2).astype(int)
    
    # Radial bins
    r_max = min(center_x, center_y)
    radial_mean = np.zeros(r_max)
    radial_std = np.zeros(r_max)
    
    for i in range(r_max):
        mask = (r == i)
        if mask.sum() > 0:
            radial_mean[i] = power_2d[mask].mean()
            radial_std[i] = power_2d[mask].std()
    
    # k 값 (wavenumber)
    k = np.arange(r_max)
    
    return k, radial_mean, radial_std


def load_model(checkpoint_path, device='cuda'):
    """체크포인트에서 모델 로드"""
    model = UNet(
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=128,
        channel_mults=(1, 2, 4, 8),
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded from: {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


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


def plot_power_spectrum_single_sample(real_image, generated_samples, cfg_scales, condition, save_path):
    """단일 샘플에 대한 파워 스펙트럼 분석 (참고 이미지 스타일)"""
    # Real 파워 스펙트럼 계산
    real_power_2d = compute_2d_power_spectrum(real_image)
    real_k, real_power, real_std = radial_profile(real_power_2d)
    
    # 각 CFG별 파워 스펙트럼 계산
    cfg_powers = {}
    for cfg_scale in cfg_scales:
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        cfg_powers[cfg_scale] = (gen_k, gen_power, gen_std)
    
    # Figure 생성
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.25)
    
    # 1. Real Image (왼쪽)
    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(real_image, cmap='viridis', origin='lower')
    ax1.set_title('Representative Dark Matter Map', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('x [pixels]', fontsize=12)
    ax1.set_ylabel('y [pixels]', fontsize=12)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('(normalized)', rotation=270, labelpad=20, fontsize=11)
    
    # 2. Power Spectrum (오른쪽)
    ax2 = fig.add_subplot(gs[1])
    
    # Real 파워 스펙트럼
    ax2.loglog(real_k[1:], real_power[1:], 'b-', linewidth=2.5, 
              label='Real', alpha=0.9, zorder=10)
    ax2.fill_between(real_k[1:], 
                     real_power[1:] - real_std[1:], 
                     real_power[1:] + real_std[1:],
                     color='b', alpha=0.2, label='Real ±1σ', zorder=5)
    
    # Generated 파워 스펙트럼들
    colors = plt.cm.rainbow(np.linspace(0, 1, len(cfg_scales)))
    for cfg_scale, color in zip(cfg_scales, colors):
        gen_k, gen_power, gen_std = cfg_powers[cfg_scale]
        ax2.loglog(gen_k[1:], gen_power[1:], '-', color=color, linewidth=2,
                  label=f'CFG={cfg_scale}', alpha=0.8)
        ax2.fill_between(gen_k[1:],
                         gen_power[1:] - gen_std[1:],
                         gen_power[1:] + gen_std[1:],
                         color=color, alpha=0.15)
    
    ax2.set_xlabel('k [arbitrary units]', fontsize=13, fontweight='bold')
    ax2.set_ylabel('P(k) [arbitrary units]', fontsize=13, fontweight='bold')
    ax2.set_title('Power Spectrum Comparison', fontsize=14, fontweight='bold', pad=10)
    ax2.legend(fontsize=10, loc='upper right', framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 정보 박스
    k_min, k_max = real_k[1], real_k[-1]
    info_text = f'Samples: {len(cfg_scales)} CFG scales\n'
    info_text += f'k range: [{k_min:.2e}, {k_max:.2e}]\n'
    info_text += f'Resolution: 256×256'
    
    ax2.text(0.05, 0.05, info_text,
            transform=ax2.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 파라미터 정보
    param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
    param_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, condition)])
    fig.suptitle(f'Condition: [{param_str}]', fontsize=11, y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def plot_power_spectrum_comparison(real_image, generated_samples, cfg_scales, save_path):
    """파워 스펙트럼 비교 플롯 (상세 버전)"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Real 파워 스펙트럼 계산
    real_power_2d = compute_2d_power_spectrum(real_image)
    real_k, real_power, real_std = radial_profile(real_power_2d)
    
    # 1. Real 2D Power Spectrum
    ax = axes[0, 0]
    im = ax.imshow(np.log10(real_power_2d + 1), cmap='hot', origin='lower')
    ax.set_title('Real Image\n2D Power Spectrum (log scale)', fontsize=12, fontweight='bold')
    ax.set_xlabel('k_x')
    ax.set_ylabel('k_y')
    plt.colorbar(im, ax=ax, label='log₁₀(Power)')
    
    # 2. Generated 2D Power Spectra
    for idx, cfg_scale in enumerate(cfg_scales[:2], 1):  # 처음 2개만
        ax = axes[0, idx]
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        
        im = ax.imshow(np.log10(gen_power_2d + 1), cmap='hot', origin='lower')
        ax.set_title(f'Generated (CFG={cfg_scale})\n2D Power Spectrum', fontsize=12, fontweight='bold')
        ax.set_xlabel('k_x')
        ax.set_ylabel('k_y')
        plt.colorbar(im, ax=ax, label='log₁₀(Power)')
    
    # 3. 1D Radial Profile - 전체 비교
    ax = axes[1, 0]
    ax.loglog(real_k[1:], real_power[1:], 'k-', linewidth=2, label='Real', alpha=0.8)
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(cfg_scales)))
    for cfg_scale, color in zip(cfg_scales, colors):
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        
        ax.loglog(gen_k[1:], gen_power[1:], '-', color=color, 
                 linewidth=1.5, label=f'CFG={cfg_scale}', alpha=0.7)
    
    ax.set_xlabel('Wavenumber k', fontsize=12)
    ax.set_ylabel('Power P(k)', fontsize=12)
    ax.set_title('1D Power Spectrum Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 4. Ratio to Real
    ax = axes[1, 1]
    for cfg_scale, color in zip(cfg_scales, colors):
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        
        ratio = gen_power[1:] / (real_power[1:] + 1e-10)
        ax.semilogx(gen_k[1:], ratio, '-', color=color, 
                   linewidth=1.5, label=f'CFG={cfg_scale}', alpha=0.7)
    
    ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Wavenumber k', fontsize=12)
    ax.set_ylabel('Power Ratio (Generated / Real)', fontsize=12)
    ax.set_title('Power Spectrum Ratio', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.5])
    
    # 5. Difference
    ax = axes[1, 2]
    for cfg_scale, color in zip(cfg_scales, colors):
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        
        diff = (gen_power[1:] - real_power[1:]) / (real_power[1:] + 1e-10) * 100
        ax.semilogx(gen_k[1:], diff, '-', color=color, 
                   linewidth=1.5, label=f'CFG={cfg_scale}', alpha=0.7)
    
    ax.axhline(y=0.0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Wavenumber k', fontsize=12)
    ax.set_ylabel('Relative Difference (%)', fontsize=12)
    ax.set_title('Power Spectrum Difference', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def plot_individual_power_spectra(real_image, generated_samples, cfg_scales, save_dir):
    """각 CFG별로 개별 상세 플롯"""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Real 파워 스펙트럼
    real_power_2d = compute_2d_power_spectrum(real_image)
    real_k, real_power, real_std = radial_profile(real_power_2d)
    
    for cfg_scale in cfg_scales:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        gen_image = generated_samples[cfg_scale]
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        
        # 2D Power Spectrum - Real
        ax = axes[0, 0]
        im = ax.imshow(np.log10(real_power_2d + 1), cmap='hot', origin='lower')
        ax.set_title('Real Image - 2D Power Spectrum', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='log₁₀(Power)')
        
        # 2D Power Spectrum - Generated
        ax = axes[0, 1]
        im = ax.imshow(np.log10(gen_power_2d + 1), cmap='hot', origin='lower')
        ax.set_title(f'Generated (CFG={cfg_scale}) - 2D Power Spectrum', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='log₁₀(Power)')
        
        # 1D Comparison
        ax = axes[1, 0]
        ax.loglog(real_k[1:], real_power[1:], 'k-', linewidth=2, label='Real', alpha=0.8)
        ax.loglog(gen_k[1:], gen_power[1:], 'r-', linewidth=2, label=f'Generated (CFG={cfg_scale})', alpha=0.8)
        ax.fill_between(real_k[1:], real_power[1:] - real_std[1:], real_power[1:] + real_std[1:], 
                        color='gray', alpha=0.2)
        ax.set_xlabel('Wavenumber k', fontsize=12)
        ax.set_ylabel('Power P(k)', fontsize=12)
        ax.set_title('1D Power Spectrum', fontsize=12, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Ratio and Difference
        ax = axes[1, 1]
        ratio = gen_power[1:] / (real_power[1:] + 1e-10)
        diff_percent = (gen_power[1:] - real_power[1:]) / (real_power[1:] + 1e-10) * 100
        
        ax2 = ax.twinx()
        
        l1 = ax.semilogx(gen_k[1:], ratio, 'b-', linewidth=2, label='Ratio', alpha=0.8)
        l2 = ax2.semilogx(gen_k[1:], diff_percent, 'g-', linewidth=2, label='Difference (%)', alpha=0.8)
        
        ax.axhline(y=1.0, color='b', linestyle='--', linewidth=1, alpha=0.5)
        ax2.axhline(y=0.0, color='g', linestyle='--', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('Wavenumber k', fontsize=12)
        ax.set_ylabel('Power Ratio (Gen/Real)', fontsize=12, color='b')
        ax2.set_ylabel('Relative Difference (%)', fontsize=12, color='g')
        ax.set_title(f'CFG={cfg_scale} - Ratio & Difference', fontsize=12, fontweight='bold')
        
        lns = l1 + l2
        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / f'power_spectrum_cfg_{cfg_scale}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved: power_spectrum_cfg_{cfg_scale}.png")


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로 설정
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/05_power_spectrum")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 데이터 로드
    print("Loading data...")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    
    _, val_loader = create_dataloaders(
        maps_path=str(maps_path),
        params_path=str(params_path),
        batch_size=32,
        train_split=0.9,
        num_workers=0
    )
    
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
    
    num_samples = min(3, len(images))  # 3개 샘플
    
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
        
        # 메인 플롯 (참고 이미지 스타일)
        print("\nCreating main power spectrum plot...")
        plot_power_spectrum_single_sample(
            real_image,
            generated_samples,
            cfg_scales,
            condition,
            output_dir / f'power_spectrum_sample_{idx:02d}.png'
        )
        
        # 전체 비교 플롯 (상세 버전)
        print("\nCreating detailed comparison plot...")
        plot_power_spectrum_comparison(
            real_image,
            generated_samples,
            cfg_scales,
            output_dir / f'power_spectrum_detailed_sample_{idx:02d}.png'
        )
        
        # 개별 상세 플롯
        print("\nCreating individual CFG plots...")
        plot_individual_power_spectra(
            real_image,
            generated_samples,
            cfg_scales,
            output_dir / f'sample_{idx:02d}'
        )
    
    # README 생성
    readme_path = output_dir / "README.md"
    with open(readme_path, 'w') as f:
        f.write(f"""# Power Spectrum Analysis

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
- Samples: {num_samples}개
- DDIM steps: 50
- Wavenumber range: k=1 ~ 128
""")
    
    print("\n" + "=" * 80)
    print("완료!")
    print("=" * 80)
    print(f"총 {num_samples}개 샘플 분석")
    print(f"출력 디렉토리: {output_dir}")
    print(f"- 메인 플롯: power_spectrum_sample_XX.png")
    print(f"- 상세 비교: power_spectrum_detailed_sample_XX.png")
    print(f"- 개별 CFG: sample_XX/power_spectrum_cfg_Y.Y.png")
    print("=" * 80)


if __name__ == "__main__":
    main()

