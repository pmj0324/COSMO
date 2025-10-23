"""
Lambda-CDM 분석 - 물리적으로 정확한 파워 스펙트럼 & 헤일로 카탈로그
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.ndimage import label, binary_erosion, binary_dilation

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


# ============================================================================
# 물리적 상수 및 설정
# ============================================================================
BOX_SIZE = 25.0  # Mpc/h
N_PIXELS = 256
PIXEL_SIZE = BOX_SIZE / N_PIXELS  # Mpc/h per pixel


def denormalize_map(normalized_map, stats):
    """정규화된 맵을 원본 스케일로 복원"""
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    maps_original = np.power(10, maps_log) - 1e-10
    
    return maps_original


# ============================================================================
# 정석 파워 스펙트럼 계산
# ============================================================================

def compute_power_spectrum_proper(image):
    """
    물리적으로 올바른 2D 파워 스펙트럼 계산
    
    1. DC 제거 (평균 빼기)
    2. FFT 및 shift
    3. 정규화 (1/N^2)
    4. 물리적 k-grid 생성
    """
    # 1. DC 제거
    image_centered = image - image.mean()
    
    # 2. FFT
    fft = np.fft.fft2(image_centered)
    fft_shift = np.fft.fftshift(fft)
    
    # 3. Power spectrum with normalization
    power_2d = np.abs(fft_shift) ** 2 / (N_PIXELS ** 2)
    
    # 4. k-grid 생성 (물리적 단위)
    kx_freq = np.fft.fftfreq(N_PIXELS, d=PIXEL_SIZE) * 2 * np.pi
    ky_freq = np.fft.fftfreq(N_PIXELS, d=PIXEL_SIZE) * 2 * np.pi
    kx_shift = np.fft.fftshift(kx_freq)
    ky_shift = np.fft.fftshift(ky_freq)
    
    kx_grid, ky_grid = np.meshgrid(kx_shift, ky_shift)
    k_grid = np.sqrt(kx_grid**2 + ky_grid**2)
    
    return power_2d, k_grid


def radial_average_proper(power_2d, k_grid, n_bins=50):
    """
    물리적 k 값을 사용한 radial averaging
    
    Args:
        power_2d: 2D power spectrum
        k_grid: 2D k-grid in physical units [h Mpc^-1]
        n_bins: number of bins for radial averaging
    
    Returns:
        k_bins: wavenumber bin centers [h Mpc^-1]
        P_k: radially averaged power
        P_k_std: standard deviation in each bin
    """
    # k 범위 설정 (0 제외)
    k_flat = k_grid.flatten()
    power_flat = power_2d.flatten()
    
    k_min = k_flat[k_flat > 0].min()
    k_max = k_flat.max()
    
    # Log bins (우주론적 관례)
    k_bins_edges = np.logspace(np.log10(k_min), np.log10(k_max), n_bins + 1)
    k_bins = (k_bins_edges[:-1] + k_bins_edges[1:]) / 2
    
    P_k = np.zeros(n_bins)
    P_k_std = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (k_flat >= k_bins_edges[i]) & (k_flat < k_bins_edges[i+1])
        if mask.sum() > 0:
            P_k[i] = power_flat[mask].mean()
            P_k_std[i] = power_flat[mask].std()
    
    return k_bins, P_k, P_k_std


# ============================================================================
# 개선된 헤일로 탐지
# ============================================================================

def calculate_hmf_proper(original_density_map, log_density_map, percentile=95.0, 
                        min_pixels=4, morphology_filter=True):
    """
    물리적으로 개선된 HMF 계산
    
    Args:
        original_density_map: 원본 밀도 맵
        log_density_map: 로그 밀도 맵
        percentile: 각 맵마다 상대적 임계치 (95 = 상위 5%)
        min_pixels: 최소 픽셀 수 (너무 작은 구조 제외)
        morphology_filter: 형태학적 필터링 적용 여부
    
    Returns:
        halo_masses: 헤일로 질량 목록
        num_halos: 헤일로 개수
    """
    # 각 맵마다 자체 임계치 사용 (상대적)
    log_threshold = np.percentile(log_density_map, percentile)
    
    # 임계치 적용
    thresholded_map = log_density_map > log_threshold
    
    # 형태학적 필터링 (옵션)
    if morphology_filter:
        # Erosion + Dilation으로 노이즈 제거 및 연결 끊기
        thresholded_map = binary_erosion(thresholded_map, iterations=1)
        thresholded_map = binary_dilation(thresholded_map, iterations=1)
    
    # 헤일로 레이블링
    labeled_array, num_features = label(thresholded_map)
    
    halo_masses = []
    
    # 각 헤일로의 질량 계산
    for halo_id in range(1, num_features + 1):
        halo_mask = (labeled_array == halo_id)
        n_pixels = halo_mask.sum()
        
        # 최소 픽셀 수 필터 (너무 작은 구조 제외)
        if n_pixels < min_pixels:
            continue
        
        # 질량 계산 (원본 스케일)
        mass = np.sum(original_density_map[halo_mask])
        halo_masses.append(mass)
    
    return np.array(halo_masses), len(halo_masses)


# ============================================================================
# 통계적 검증
# ============================================================================

def compute_chi_squared(real_power, gen_powers, real_std, gen_std):
    """
    파워 스펙트럼 chi-squared 계산
    
    χ² = Σ (P_gen - P_real)² / (σ_gen² + σ_real²)
    """
    # 평균 생성 파워
    gen_mean = gen_powers.mean(axis=0)
    
    # 분산 합
    variance_sum = real_std**2 + gen_std**2
    
    # 0으로 나누기 방지
    variance_sum = np.maximum(variance_sum, 1e-10)
    
    # Chi-squared
    chi2 = np.sum((gen_mean - real_power)**2 / variance_sum)
    
    # Reduced chi-squared
    n_bins = len(real_power)
    chi2_reduced = chi2 / n_bins
    
    return chi2, chi2_reduced


def compute_relative_error_by_scale(k_bins, real_power, gen_mean):
    """
    k 영역별 상대 오차 계산
    """
    relative_error = np.abs(gen_mean - real_power) / (real_power + 1e-10) * 100
    
    # k 영역 분류
    k_low = k_bins < 1.0
    k_mid = (k_bins >= 1.0) & (k_bins < 5.0)
    k_high = k_bins >= 5.0
    
    errors = {
        'low_k': relative_error[k_low].mean() if k_low.sum() > 0 else 0,
        'mid_k': relative_error[k_mid].mean() if k_mid.sum() > 0 else 0,
        'high_k': relative_error[k_high].mean() if k_high.sum() > 0 else 0,
    }
    
    return errors


# ============================================================================
# 플롯 함수들
# ============================================================================

def plot_power_spectrum_proper(real_image, generated_samples, condition, save_path, model_name):
    """물리적으로 정확한 파워 스펙트럼 플롯"""
    # Real 파워 스펙트럼 (정석)
    real_power_2d, k_grid = compute_power_spectrum_proper(real_image)
    k_bins, real_P_k, real_std = radial_average_proper(real_power_2d, k_grid)
    
    # Generated 파워 스펙트럼들
    gen_P_ks = []
    for gen_image in generated_samples:
        gen_power_2d, _ = compute_power_spectrum_proper(gen_image)
        _, gen_P_k, _ = radial_average_proper(gen_power_2d, k_grid)
        gen_P_ks.append(gen_P_k)
    
    gen_P_ks = np.array(gen_P_ks)
    gen_mean = gen_P_ks.mean(axis=0)
    gen_std = gen_P_ks.std(axis=0)
    
    # Chi-squared 계산
    chi2, chi2_reduced = compute_chi_squared(real_P_k, gen_P_ks, real_std, gen_std)
    
    # 상대 오차
    errors = compute_relative_error_by_scale(k_bins, real_P_k, gen_mean)
    
    # Figure 생성
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.25)
    
    # 1. CAMELS Image (왼쪽) - 물리적 단위
    ax1 = fig.add_subplot(gs[0])
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    im = ax1.imshow(real_image, cmap='inferno', origin='lower', extent=extent)
    ax1.set_xlabel('[Mpc/h]', fontsize=12)
    ax1.set_ylabel('[Mpc/h]', fontsize=12)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('log$_{10}$(Density)', rotation=270, labelpad=20, fontsize=11)
    
    # 2. Power Spectrum (오른쪽)
    ax2 = fig.add_subplot(gs[1])
    
    # CAMELS
    ax2.loglog(k_bins, real_P_k, 'b-', linewidth=2.5, 
              label=f'CAMELS (n=1)', alpha=0.9, zorder=10)
    
    # Generated 평균 ±1σ
    ax2.loglog(k_bins, gen_mean, 'r-', linewidth=2.5,
              label=f'Generated (n={len(generated_samples)})', alpha=0.9, zorder=9)
    ax2.fill_between(k_bins, 
                     gen_mean - gen_std, 
                     gen_mean + gen_std,
                     color='r', alpha=0.2, label='Generated ±1σ', zorder=5)
    
    ax2.set_xlabel('$k$ [h Mpc$^{-1}$]', fontsize=13, fontweight='bold')
    ax2.set_ylabel('$P(k)$', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 파라미터 정보 (숫자만)
    param_str = ', '.join([f'{val:.3f}' for val in condition])
    fig.suptitle(f'[{param_str}]', fontsize=11, y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved: {save_path}")
    print(f"  χ²_ν = {chi2_reduced:.3f}")
    print(f"  Relative errors: low-k={errors['low_k']:.1f}%, mid-k={errors['mid_k']:.1f}%, high-k={errors['high_k']:.1f}%")


def plot_hmf_proper(real_image, generated_samples, save_path, model_name, stats, percentile=95.0):
    """물리적으로 개선된 HMF 플롯 - 면적 정규화"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 면적 계산 (동일 면적)
    map_area = BOX_SIZE ** 2  # (Mpc/h)²
    
    # Real HMF
    real_original = denormalize_map(real_image, stats)
    real_log = np.log10(real_original + 1e-10)
    real_masses, real_num_halos = calculate_hmf_proper(
        real_original, real_log, percentile=percentile, 
        min_pixels=4, morphology_filter=True
    )
    
    print(f"\n  Real: {real_num_halos} halos detected")
    
    # Generated HMF (각 맵마다 자체 임계치)
    all_gen_masses = []
    num_halos_list = []
    
    for i, gen_image in enumerate(generated_samples):
        gen_original = denormalize_map(gen_image, stats)
        gen_log = np.log10(gen_original + 1e-10)
        gen_masses, gen_num_halos = calculate_hmf_proper(
            gen_original, gen_log, percentile=percentile,
            min_pixels=4, morphology_filter=True
        )
        all_gen_masses.append(gen_masses)
        num_halos_list.append(gen_num_halos)
    
    avg_num_halos = np.mean(num_halos_list)
    print(f"  Generated: {avg_num_halos:.1f} halos (average over {len(generated_samples)} samples)")
    
    # 1. HMF 히스토그램 (왼쪽) - 면적 정규화 (밀도)
    ax1 = axes[0]
    
    if len(real_masses) > 0:
        mass_min = real_masses.min()
        mass_max = real_masses.max()
        
        # Generated도 고려
        all_gen_combined = np.concatenate(all_gen_masses) if all_gen_masses else np.array([])
        if len(all_gen_combined) > 0:
            mass_min = min(mass_min, all_gen_combined.min())
            mass_max = max(mass_max, all_gen_combined.max())
        
        bins = np.logspace(np.log10(mass_min), np.log10(mass_max), 30)
        
        # CAMELS HMF (밀도: count / area)
        real_counts, _ = np.histogram(real_masses, bins=bins)
        real_density = real_counts / map_area
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
        ax1.loglog(bin_centers, real_density, 'b-', linewidth=2.5, 
                  marker='o', markersize=4, label='CAMELS', alpha=0.9, zorder=10)
        
        # Generated HMF (per-map 평균 밀도)
        if len(all_gen_masses) > 0:
            gen_densities = []
            for masses in all_gen_masses:
                if len(masses) > 0:
                    gen_counts, _ = np.histogram(masses, bins=bins)
                    gen_density = gen_counts / map_area
                    gen_densities.append(gen_density)
            
            if gen_densities:
                gen_densities = np.array(gen_densities)
                gen_density_mean = gen_densities.mean(axis=0)
                gen_density_std = gen_densities.std(axis=0)
                
                ax1.loglog(bin_centers, gen_density_mean, 'r-', linewidth=2.5,
                          marker='s', markersize=4, label=f'Generated (n={len(generated_samples)})', 
                          alpha=0.9, zorder=9)
                ax1.fill_between(bin_centers,
                                gen_density_mean - gen_density_std,
                                gen_density_mean + gen_density_std,
                                color='r', alpha=0.2, label='Generated ±1σ', zorder=5)
    
    ax1.set_xlabel('Halo Mass', fontsize=13, fontweight='bold')
    ax1.set_ylabel('$n(M)$ [(Mpc/h)$^{-2}$]', fontsize=13, fontweight='bold')
    ax1.set_title(f'HMF (Area-normalized)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, framealpha=0.9)
    ax1.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 2. 누적 HMF (오른쪽) - per-map 비교
    ax2 = axes[1]
    
    if len(real_masses) > 0:
        sorted_real = np.sort(real_masses)[::-1]
        ax2.loglog(sorted_real, np.arange(1, len(sorted_real) + 1), 
                  'b-', linewidth=2.5, label='CAMELS', alpha=0.9, zorder=10)
    
    # Generated 각 샘플 (얇은 선 - per-map)
    colors = plt.cm.Reds(np.linspace(0.3, 0.7, len(generated_samples)))
    for i, masses in enumerate(all_gen_masses):
        if len(masses) > 0:
            sorted_gen = np.sort(masses)[::-1]
            ax2.loglog(sorted_gen, np.arange(1, len(sorted_gen) + 1),
                      '-', color=colors[i], linewidth=1.2, alpha=0.3, 
                      label='Generated (individual)' if i == 0 else '')
    
    # Generated 평균 곡선 계산 (공통 mass bins에서)
    if len(all_gen_masses) > 0 and len(real_masses) > 0:
        # 공통 mass bins
        all_masses = np.concatenate([real_masses] + all_gen_masses)
        mass_bins = np.logspace(np.log10(all_masses.min()), np.log10(all_masses.max()), 50)
        
        # 각 샘플의 N(>M) 계산
        gen_cumulative = []
        for masses in all_gen_masses:
            if len(masses) > 0:
                N_greater_M = np.array([np.sum(masses > M) for M in mass_bins])
                gen_cumulative.append(N_greater_M)
        
        if gen_cumulative:
            gen_cumulative = np.array(gen_cumulative)
            gen_mean_N = gen_cumulative.mean(axis=0)
            gen_std_N = gen_cumulative.std(axis=0)
            
            # 평균 곡선
            mask = gen_mean_N > 0
            ax2.loglog(mass_bins[mask], gen_mean_N[mask], 
                      'r-', linewidth=2.5, label='Generated (mean)', alpha=0.9, zorder=9)
            
            # ±1σ 밴드
            ax2.fill_between(mass_bins[mask],
                            np.maximum(gen_mean_N[mask] - gen_std_N[mask], 0.5),
                            gen_mean_N[mask] + gen_std_N[mask],
                            color='r', alpha=0.2, label='Generated ±1σ', zorder=5)
    
    ax2.set_xlabel('Halo Mass', fontsize=13, fontweight='bold')
    ax2.set_ylabel('$N(>M)$', fontsize=13, fontweight='bold')
    ax2.set_title('Cumulative HMF (per-map)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11, framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved HMF: {save_path}")
    print(f"  Real halos: {real_num_halos}")
    print(f"  Generated halos (avg): {avg_num_halos:.1f}")


# ============================================================================
# Lambda-CDM 파라미터 찾기
# ============================================================================

def find_lambda_cdm_like_params(params_normalized, params_min, params_max):
    """Lambda-CDM과 가장 유사한 파라미터 찾기"""
    params_original = params_normalized * (params_max - params_min) + params_min
    
    # Lambda-CDM (Planck 2018)
    lambda_cdm = np.array([0.315, 0.811, 0.0, 0.0, 0.0, 0.0])
    
    # 거리 계산 (Omega_m과 sigma_8에 높은 가중치)
    weights = np.array([1.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    distances = np.sqrt(np.sum(weights * (params_original - lambda_cdm)**2, axis=1))
    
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
    print("=" * 80)
    
    return closest_idx, params_normalized[closest_idx]


def load_model(checkpoint_path, device='cuda'):
    """Original UNet 로드"""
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
    
    print(f"\n✓ Model loaded")
    print(f"  Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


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
    """개별 샘플 그리드 (Generated 10개만)"""
    n_samples = len(generated_samples)
    n_cols = 5
    n_rows = (n_samples + n_cols - 1) // n_cols  # Real 제외
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()
    
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    
    # Generated만 표시 (Real 제외) - inferno colormap
    for i, gen_sample in enumerate(generated_samples):
        if i < len(axes):
            axes[i].imshow(gen_sample, cmap='inferno', origin='lower', extent=extent)
            axes[i].set_title(f'Generated #{i+1}', fontsize=10)
            axes[i].set_xlabel('[Mpc/h]', fontsize=8)
            axes[i].set_ylabel('[Mpc/h]', fontsize=8)
    
    # Hide unused
    for i in range(len(generated_samples), len(axes)):
        axes[i].axis('off')
    
    # 타이틀 (숫자만)
    param_str = ', '.join([f'{val:.3f}' for val in condition])
    fig.suptitle(f'[{param_str}]', fontsize=12, y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def save_npz(real_image, generated_samples, condition, save_path):
    """NPZ 저장"""
    data = {
        'real_image': real_image,
        'condition': condition.cpu().numpy(),
        'param_names': np.array(['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']),
        'cfg_scale': 3.0,
        'num_samples': len(generated_samples),
        'box_size_Mpc_h': BOX_SIZE,
    }
    
    for i, sample in enumerate(generated_samples):
        data[f'generated_{i:02d}'] = sample
    
    np.savez_compressed(save_path, **data)
    print(f"✓ Saved NPZ: {save_path}")


def save_readme(output_dir, model_name, num_samples):
    """README 생성"""
    readme_path = output_dir / "README.md"
    readme_content = f"""# Lambda-CDM Analysis (Physically Proper) - {model_name}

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
1. ✅ Box size: {BOX_SIZE} Mpc/h
2. ✅ 2D 맵 축: Distance [Mpc/h]
3. ✅ 파워 스펙트럼 k: h Mpc⁻¹

## Lambda-CDM Parameters (Planck 2018)

- **Omega_m**: ~0.315
- **sigma_8**: ~0.811

## 생성 설정

- **Model**: {model_name}
- **CFG Scale**: 3.0 (고정)
- **Samples**: {num_samples}개 (같은 조건, 다른 노이즈)
- **DDIM steps**: 50

## 파일 설명

- `power_spectrum_lambda_cdm.png`: 파워 스펙트럼 분석
  - 왼쪽: Dark Matter Map (25×25 Mpc/h)
  - 오른쪽: P(k) with χ²_ν, k-domain errors

- `hmf_comparison.png`: HMF 비교
  - 왼쪽: HMF 히스토그램
  - 오른쪽: Cumulative N(>M)
  - 임계치: 각 맵마다 상위 5%

- `samples.png`: {num_samples}개 샘플 그리드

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
"""
    
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print(f"✓ Saved README: {readme_path}")


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/10_lambda_cdm_inferno")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 데이터 로드
    print("Loading data...")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    stats_path = data_dir / "normalization_stats.npy"
    
    stats = np.load(stats_path, allow_pickle=True).item()
    
    _, val_loader = create_dataloaders(
        maps_path=str(maps_path),
        params_path=str(params_path),
        batch_size=1500,
        train_split=0.9,
        num_workers=0
    )
    
    images, params = next(iter(val_loader))
    
    # Lambda-CDM 파라미터 찾기
    closest_idx, lambda_cdm_condition = find_lambda_cdm_like_params(
        params.numpy(), 
        stats['params_min'], 
        stats['params_max']
    )
    
    real_image = images[closest_idx, 0].numpy()
    lambda_cdm_condition = torch.from_numpy(lambda_cdm_condition).float()
    
    # 모델 로드
    print("\nLoading model...")
    model = load_model(checkpoint_path, device)
    
    # 디퓨전
    diffusion = GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    # 10번 샘플링
    print(f"\n{'='*80}")
    print("Generating 10 samples with CFG=3.0...")
    print(f"{'='*80}")
    
    generated_samples = generate_multiple_samples(
        model, diffusion, lambda_cdm_condition, 
        num_samples=10, cfg_scale=3.0, device=device
    )
    
    # 파워 스펙트럼 분석
    print("\n" + "=" * 80)
    print("Power Spectrum Analysis (Physically Proper)")
    print("=" * 80)
    plot_power_spectrum_proper(
        real_image,
        generated_samples,
        lambda_cdm_condition,
        output_dir / 'power_spectrum_lambda_cdm.png',
        'Original UNet-128'
    )
    
    # HMF 분석
    print("\n" + "=" * 80)
    print("Halo Mass Function Analysis (Physically Proper)")
    print("=" * 80)
    plot_hmf_proper(
        real_image,
        generated_samples,
        output_dir / 'hmf_comparison.png',
        'Original UNet-128',
        stats,
        percentile=95.0
    )
    
    # 샘플 시각화
    print("\nSaving samples...")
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
    
    # README
    save_readme(output_dir, 'Original UNet-128', len(generated_samples))
    
    print("\n" + "=" * 80)
    print("✅ 분석 완료!")
    print("=" * 80)
    print(f"출력 디렉토리: {output_dir}")
    print(f"- power_spectrum_lambda_cdm.png (χ²_ν 포함)")
    print(f"- hmf_comparison.png (per-map threshold)")
    print(f"- samples.png")
    print(f"- lambda_cdm_samples.npz")
    print("=" * 80)


if __name__ == "__main__":
    main()

