"""
Lambda-CDM과 가장 유사한 파라미터로 반복 샘플링 + 파워 스펙트럼 분석
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.ndimage import label

from model_simple import SimpleUNet as UNet
from model_unet_variants import CompactUNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


def denormalize_map(normalized_map, stats):
    """정규화된 맵을 원래 스케일로 복원"""
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    
    # Step 1: [-1, 1] → log scale
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    
    # Step 2: log scale → original
    maps_original = np.power(10, maps_log) - 1e-10
    
    return maps_original


def compute_2d_power_spectrum(image):
    """2D 파워 스펙트럼 계산"""
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    power = np.abs(fft_shift) ** 2
    return power


def calculate_hmf(original_density_map, log_density_map, log_density_threshold):
    """
    헤일로 질량 함수 계산
    
    Args:
        original_density_map: 원본 선형 스케일 밀도 맵 (질량 계산용)
        log_density_map: 로그 변환된 밀도 맵 (임계치 적용용)
        log_density_threshold: 로그 스케일 밀도의 임계치
    
    Returns:
        헤일로 질량 목록
    """
    # 임계치 적용
    thresholded_map = log_density_map > log_density_threshold
    
    # 헤일로 탐지 (Connected-Component Labeling)
    labeled_array, num_features = label(thresholded_map)
    
    halo_masses = []
    
    # 각 헤일로의 질량 계산
    for halo_id in range(1, num_features + 1):
        halo_mask = (labeled_array == halo_id)
        mass = np.sum(original_density_map[halo_mask])
        halo_masses.append(mass)
    
    return np.array(halo_masses), num_features


def radial_profile(power_2d):
    """2D 파워 스펙트럼을 radial average로 1D로 변환"""
    h, w = power_2d.shape
    center_y, center_x = h // 2, w // 2
    
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2).astype(int)
    
    r_max = min(center_x, center_y)
    radial_mean = np.zeros(r_max)
    radial_std = np.zeros(r_max)
    
    for i in range(r_max):
        mask = (r == i)
        if mask.sum() > 0:
            radial_mean[i] = power_2d[mask].mean()
            radial_std[i] = power_2d[mask].std()
    
    k = np.arange(r_max)
    return k, radial_mean, radial_std


def find_lambda_cdm_like_params(params_normalized, params_min, params_max):
    """Lambda-CDM과 가장 유사한 파라미터 찾기
    
    Lambda-CDM (Planck 2018):
    - Omega_m ~ 0.315
    - sigma_8 ~ 0.811
    """
    # 정규화 해제
    params_original = params_normalized * (params_max - params_min) + params_min
    
    # Lambda-CDM 값
    lambda_cdm = np.array([0.315, 0.811, 0.0, 0.0, 0.0, 0.0])  # 나머지는 기본값 0
    
    # 거리 계산 (첫 2개 파라미터만 사용)
    weights = np.array([1.0, 1.0, 0.1, 0.1, 0.1, 0.1])  # Omega_m과 sigma_8에 가중치
    distances = np.sqrt(np.sum(weights * (params_original - lambda_cdm)**2, axis=1))
    
    # 가장 가까운 인덱스
    closest_idx = np.argmin(distances)
    
    print("\n" + "=" * 80)
    print("Lambda-CDM과 가장 유사한 파라미터 찾기")
    print("=" * 80)
    print(f"\nLambda-CDM (Planck 2018):")
    print(f"  Omega_m: {lambda_cdm[0]:.4f}")
    print(f"  sigma_8: {lambda_cdm[1]:.4f}")
    print(f"\n가장 가까운 샘플 (index={closest_idx}):")
    param_names = ['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']
    for name, val in zip(param_names, params_original[closest_idx]):
        print(f"  {name}: {val:.4f}")
    print(f"\n거리: {distances[closest_idx]:.6f}")
    print(f"정규화된 값: {params_normalized[closest_idx]}")
    print("=" * 80)
    
    return closest_idx, params_normalized[closest_idx]


def load_original_unet(checkpoint_path, device='cuda'):
    """기존 UNet 모델 로드"""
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
    
    print(f"\n✓ Original UNet loaded")
    print(f"  Checkpoint: {checkpoint_path.name}")
    print(f"  Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


def load_compact_unet(checkpoint_path, device='cuda'):
    """CompactUNet-FiLM 모델 로드"""
    model = CompactUNet(
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=64,
        channel_mults=(1, 2, 4),
        time_dim=256,
        conditioning_mode='film',
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"\n✓ CompactUNet-FiLM loaded")
    print(f"  Checkpoint: {checkpoint_path.name}")
    print(f"  Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


def generate_multiple_samples(model, diffusion, condition, num_samples=10, cfg_scale=3.0, device='cuda'):
    """같은 조건으로 여러 번 샘플링 (다른 노이즈)"""
    samples = []
    
    for i in tqdm(range(num_samples), desc=f'Sampling (CFG={cfg_scale})'):
        with torch.no_grad():
            sample = diffusion.ddim_sample(
                model,
                shape=(1, 1, 256, 256),
                cond=condition.unsqueeze(0).to(device),
                ddim_timesteps=50,
                cfg_scale=cfg_scale,
                progress=False
            )
        samples.append(sample[0, 0].cpu().numpy())
    
    return samples


def plot_hmf_comparison(real_image, generated_samples, save_path, model_name, stats, percentile=95.0):
    """헤일로 질량 함수 비교"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 원본 스케일로 변환
    real_original = denormalize_map(real_image, stats)
    real_log = np.log10(real_original + 1e-10)
    
    # Real HMF 계산
    log_threshold = np.percentile(real_log, percentile)
    real_masses, real_num_halos = calculate_hmf(real_original, real_log, log_threshold)
    
    print(f"\n  Real: {real_num_halos} halos detected")
    
    # Generated HMF 계산
    all_gen_masses = []
    for i, gen_image in enumerate(generated_samples):
        gen_original = denormalize_map(gen_image, stats)
        gen_log = np.log10(gen_original + 1e-10)
        gen_masses, gen_num_halos = calculate_hmf(gen_original, gen_log, log_threshold)
        all_gen_masses.append(gen_masses)
        if i == 0:
            print(f"  Generated samples: {gen_num_halos} halos (avg)")
    
    # 1. HMF 비교 (왼쪽)
    ax1 = axes[0]
    
    if len(real_masses) > 0:
        # Real HMF
        bins = np.logspace(np.log10(real_masses.min()), np.log10(real_masses.max()), 30)
        ax1.hist(real_masses, bins=bins, alpha=0.7, color='blue', 
                edgecolor='black', linewidth=1.5, label='Real', zorder=10)
    
    # Generated HMF (모든 샘플 합쳐서)
    all_gen_masses_combined = np.concatenate(all_gen_masses)
    if len(all_gen_masses_combined) > 0:
        ax1.hist(all_gen_masses_combined, bins=bins, alpha=0.5, color='red',
                edgecolor='black', linewidth=1, label=f'Generated (n={len(generated_samples)})')
    
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Halo Mass [arbitrary units]', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=13, fontweight='bold')
    ax1.set_title(f'Halo Mass Function (HMF)\nThreshold: Top {100-percentile:.1f}%', 
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, framealpha=0.9)
    ax1.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 2. 누적 분포 (오른쪽)
    ax2 = axes[1]
    
    if len(real_masses) > 0:
        sorted_real = np.sort(real_masses)[::-1]
        ax2.loglog(sorted_real, np.arange(1, len(sorted_real) + 1), 
                  'b-', linewidth=2.5, label='Real', alpha=0.9, zorder=10)
    
    # Generated 누적 분포 (각 샘플별로)
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(generated_samples)))
    for i, masses in enumerate(all_gen_masses):
        if len(masses) > 0:
            sorted_gen = np.sort(masses)[::-1]
            ax2.loglog(sorted_gen, np.arange(1, len(sorted_gen) + 1),
                      '-', color=colors[i], linewidth=1.5, alpha=0.5)
    
    # 평균 라인
    if len(all_gen_masses_combined) > 0:
        sorted_combined = np.sort(all_gen_masses_combined)[::-1]
        ax2.loglog(sorted_combined, np.arange(1, len(sorted_combined) + 1),
                  'r-', linewidth=2.5, label='Generated (all)', alpha=0.9, zorder=5)
    
    ax2.set_xlabel('Halo Mass [arbitrary units]', fontsize=13, fontweight='bold')
    ax2.set_ylabel('N(>M)', fontsize=13, fontweight='bold')
    ax2.set_title('Cumulative HMF', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11, framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 전체 제목
    fig.suptitle(f'Halo Catalog Analysis - {model_name}', fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved HMF: {save_path}")
    
    # 통계 출력
    print(f"\n  HMF Statistics:")
    print(f"    Real: {len(real_masses)} halos, Mass range: [{real_masses.min():.2e}, {real_masses.max():.2e}]")
    print(f"    Generated: {len(all_gen_masses_combined)} halos total, Mass range: [{all_gen_masses_combined.min():.2e}, {all_gen_masses_combined.max():.2e}]")


def plot_lambda_cdm_power_spectrum(real_image, generated_samples, condition, save_path, model_name):
    """Lambda-CDM 파라미터로 생성한 샘플들의 파워 스펙트럼"""
    # 물리적 스케일 설정
    box_size = 25.0  # Mpc/h
    n_pixels = 256
    pixel_size = box_size / n_pixels  # Mpc/h per pixel
    
    # Real 파워 스펙트럼
    real_power_2d = compute_2d_power_spectrum(real_image)
    real_k, real_power, real_std = radial_profile(real_power_2d)
    
    # k를 물리적 단위로 변환 (pixel^-1 → h Mpc^-1)
    # k_physical = k_pixel / pixel_size = k_pixel * n_pixels / box_size
    k_physical = real_k * n_pixels / box_size
    
    # 생성된 샘플들의 파워 스펙트럼 (평균 + 표준편차)
    gen_powers = []
    for gen_image in generated_samples:
        gen_power_2d = compute_2d_power_spectrum(gen_image)
        gen_k, gen_power, gen_std = radial_profile(gen_power_2d)
        gen_powers.append(gen_power)
    
    gen_powers = np.array(gen_powers)
    gen_mean = gen_powers.mean(axis=0)
    gen_std = gen_powers.std(axis=0)
    
    # Figure 생성
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.25)
    
    # 1. Real Image (왼쪽) - 물리적 거리 단위
    ax1 = fig.add_subplot(gs[0])
    
    # extent를 사용해 물리적 단위로 표시
    extent = [0, box_size, 0, box_size]  # [left, right, bottom, top] in Mpc/h
    im = ax1.imshow(real_image, cmap='viridis', origin='lower', extent=extent)
    ax1.set_title('Representative Dark Matter Map (log scale)', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('x [Mpc/h]', fontsize=12)
    ax1.set_ylabel('y [Mpc/h]', fontsize=12)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('log$_{10}$(Density)', rotation=270, labelpad=20, fontsize=11)
    
    # 2. Power Spectrum (오른쪽) - 물리적 k 단위
    ax2 = fig.add_subplot(gs[1])
    
    # Real 파워 스펙트럼
    ax2.loglog(k_physical[1:], real_power[1:], 'b-', linewidth=2.5, 
              label=f'Real (n=1)', alpha=0.9, zorder=10)
    
    # Generated 파워 스펙트럼 평균
    ax2.loglog(k_physical[1:], gen_mean[1:], 'r-', linewidth=2.5,
              label=f'Generated (n={len(generated_samples)})', alpha=0.9, zorder=9)
    ax2.fill_between(k_physical[1:], 
                     gen_mean[1:] - gen_std[1:], 
                     gen_mean[1:] + gen_std[1:],
                     color='r', alpha=0.2, label='Generated ±1σ', zorder=5)
    
    ax2.set_xlabel('$k$ [h Mpc$^{-1}$]', fontsize=13, fontweight='bold')
    ax2.set_ylabel('$P(k)$ [arbitrary units]', fontsize=13, fontweight='bold')
    ax2.set_title(f'Average Power Spectrum', fontsize=14, fontweight='bold', pad=10)
    ax2.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 정보 박스
    k_min_phys, k_max_phys = k_physical[1], k_physical[-1]
    info_text = f'Samples: {len(generated_samples)}\n'
    info_text += f'k range: [{k_min_phys:.2f}, {k_max_phys:.2f}] h Mpc$^{{-1}}$\n'
    info_text += f'Box size: {box_size} Mpc/h\n'
    info_text += f'CFG scale: 3.0\n'
    info_text += f'Resolution: 256×256'
    
    ax2.text(0.05, 0.05, info_text,
            transform=ax2.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 파라미터 정보 (Lambda-CDM like)
    param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
    param_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, condition)])
    fig.suptitle(f'Lambda-CDM like Condition: [{param_str}]', fontsize=11, y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 데이터 경로
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    stats_path = data_dir / "normalization_stats.npy"
    
    # 정규화 통계 로드
    stats = np.load(stats_path, allow_pickle=True).item()
    
    # 데이터 로드
    print("Loading data...")
    _, val_loader = create_dataloaders(
        maps_path=str(maps_path),
        params_path=str(params_path),
        batch_size=1500,  # 전체 validation 데이터
        train_split=0.9,
        num_workers=0
    )
    
    images, params = next(iter(val_loader))
    
    # Lambda-CDM과 가장 유사한 파라미터 찾기
    closest_idx, lambda_cdm_condition = find_lambda_cdm_like_params(
        params.numpy(), 
        stats['params_min'], 
        stats['params_max']
    )
    
    real_image = images[closest_idx, 0].numpy()
    lambda_cdm_condition = torch.from_numpy(lambda_cdm_condition).float()
    
    # 디퓨전 설정
    diffusion = GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    # Original UNet만 사용
    models_to_test = [
        {
            'name': 'Original UNet-128',
            'checkpoint': Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt"),
            'output_dir': Path("/home/work/Cosmology/COSMO/plots/07_lambda_cdm_analysis"),
            'loader_func': load_original_unet,
        },
    ]
    
    # 각 모델별로 처리
    for model_config in models_to_test:
        print(f"\n{'='*80}")
        print(f"Model: {model_config['name']}")
        print(f"{'='*80}")
        
        checkpoint_path = model_config['checkpoint']
        
        if not checkpoint_path.exists():
            print(f"⚠️  Checkpoint not found: {checkpoint_path}")
            print(f"   Skipping {model_config['name']}...")
            continue
        
        # 출력 디렉토리
        output_dir = model_config['output_dir']
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # 모델 로드
        print("\nLoading model...")
        model = model_config['loader_func'](checkpoint_path, device)
        
        # 10번 샘플링 (CFG=3.0)
        print(f"\nGenerating 10 samples with CFG=3.0...")
        generated_samples = generate_multiple_samples(
            model, diffusion, lambda_cdm_condition, 
            num_samples=10, cfg_scale=3.0, device=device
        )
        
        # 메인 플롯
        print("\nCreating power spectrum plot...")
        plot_lambda_cdm_power_spectrum(
            real_image,
            generated_samples,
            lambda_cdm_condition,
            output_dir / f'power_spectrum_lambda_cdm.png',
            model_config['name']
        )
        
        # 개별 샘플들 시각화
        print("\nSaving individual samples...")
        save_individual_samples(
            real_image,
            generated_samples,
            lambda_cdm_condition,
            output_dir / 'samples.png'
        )
        
        # NPZ 저장
        print("\nSaving NPZ...")
        save_npz(
            real_image,
            generated_samples,
            lambda_cdm_condition,
            output_dir / 'lambda_cdm_samples.npz'
        )
        
        # HMF 분석
        print("\nAnalyzing Halo Mass Function...")
        plot_hmf_comparison(
            real_image,
            generated_samples,
            output_dir / 'hmf_comparison.png',
            model_config['name'],
            stats,
            percentile=95.0
        )
        
        # README
        save_readme(output_dir, model_config['name'], len(generated_samples))
        
        # 메모리 정리
        del model
        torch.cuda.empty_cache() if device == 'cuda' else None
    
    print("\n" + "=" * 80)
    print("✅ 모든 모델 분석 완료!")
    print("=" * 80)


def generate_multiple_samples(model, diffusion, condition, num_samples=10, cfg_scale=3.0, device='cuda'):
    """같은 조건으로 여러 번 샘플링"""
    samples = []
    
    for i in tqdm(range(num_samples), desc=f'Sampling (CFG={cfg_scale})'):
        with torch.no_grad():
            sample = diffusion.ddim_sample(
                model,
                shape=(1, 1, 256, 256),
                cond=condition.unsqueeze(0).to(device),
                ddim_timesteps=50,
                cfg_scale=cfg_scale,
                progress=False
            )
        samples.append(sample[0, 0].cpu().numpy())
    
    return samples


def save_individual_samples(real_image, generated_samples, condition, save_path):
    """개별 샘플들을 그리드로 표시"""
    n_samples = len(generated_samples)
    n_cols = 5
    n_rows = (n_samples + n_cols) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()
    
    # Real image
    axes[0].imshow(real_image, cmap='viridis')
    axes[0].set_title('Real Image', fontsize=11, fontweight='bold')
    axes[0].axis('off')
    
    # Generated samples
    for i, gen_sample in enumerate(generated_samples, 1):
        if i < len(axes):
            axes[i].imshow(gen_sample, cmap='viridis')
            axes[i].set_title(f'Generated #{i}', fontsize=10)
            axes[i].axis('off')
    
    # Hide unused axes
    for i in range(len(generated_samples) + 1, len(axes)):
        axes[i].axis('off')
    
    # Title
    param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
    param_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, condition)])
    fig.suptitle(f'Lambda-CDM like samples (CFG=3.0)\nCondition: [{param_str}]', 
                fontsize=12, y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def save_npz(real_image, generated_samples, condition, save_path):
    """NPZ 파일로 저장"""
    data = {
        'real_image': real_image,
        'condition': condition.cpu().numpy(),
        'param_names': np.array(['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']),
        'cfg_scale': 3.0,
        'num_samples': len(generated_samples),
    }
    
    for i, sample in enumerate(generated_samples):
        data[f'generated_{i:02d}'] = sample
    
    np.savez_compressed(save_path, **data)
    print(f"✓ Saved NPZ: {save_path}")


def save_readme(output_dir, model_name, num_samples):
    """README 생성"""
    readme_path = output_dir / "README.md"
    with open(readme_path, 'w') as f:
        f.write(f"""# Lambda-CDM Analysis - {model_name}

## 설명

Lambda-CDM (Planck 2018)과 가장 유사한 cosmological parameters를 찾아,
그 조건으로 {num_samples}번 반복 샘플링하여 파워 스펙트럼과 헤일로 카탈로그를 분석합니다.

## Lambda-CDM Parameters

- **Omega_m**: ~0.315
- **sigma_8**: ~0.811
- 나머지 파라미터들: 기본값

## 생성 설정

- **Model**: {model_name}
- **CFG Scale**: 3.0 (고정)
- **Samples**: {num_samples}개 (같은 조건, 다른 노이즈)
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
- `samples.png`: 생성된 {num_samples}개 샘플 그리드
  - Real + Generated samples

- `lambda_cdm_samples.npz`: 모든 데이터
  - real_image
  - generated_00 ~ generated_{num_samples-1:02d}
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
""")
    print(f"✓ Saved README: {readme_path}")


if __name__ == "__main__":
    main()

