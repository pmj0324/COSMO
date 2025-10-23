"""
파라미터 인퍼런스: Real 이미지 → Cosmological Parameters 추정
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.optimize import minimize
from scipy.ndimage import label

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


# 물리적 설정
BOX_SIZE = 25.0
N_PIXELS = 256


def denormalize_map(normalized_map, stats):
    """정규화된 맵을 원본 스케일로 복원"""
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    maps_original = np.power(10, maps_log) - 1e-10
    return maps_original


def compute_power_spectrum_proper(image):
    """물리적으로 올바른 파워 스펙트럼"""
    image_centered = image - image.mean()
    fft = np.fft.fft2(image_centered)
    fft_shift = np.fft.fftshift(fft)
    power_2d = np.abs(fft_shift) ** 2 / (N_PIXELS ** 2)
    
    kx_freq = np.fft.fftfreq(N_PIXELS, d=BOX_SIZE/N_PIXELS) * 2 * np.pi
    ky_freq = np.fft.fftfreq(N_PIXELS, d=BOX_SIZE/N_PIXELS) * 2 * np.pi
    kx_shift = np.fft.fftshift(kx_freq)
    ky_shift = np.fft.fftshift(ky_freq)
    kx_grid, ky_grid = np.meshgrid(kx_shift, ky_shift)
    k_grid = np.sqrt(kx_grid**2 + ky_grid**2)
    
    return power_2d, k_grid


def radial_average_proper(power_2d, k_grid, n_bins=50):
    """Radial averaging"""
    k_flat = k_grid.flatten()
    power_flat = power_2d.flatten()
    
    k_min = k_flat[k_flat > 0].min()
    k_max = k_flat.max()
    
    k_bins_edges = np.logspace(np.log10(k_min), np.log10(k_max), n_bins + 1)
    k_bins = (k_bins_edges[:-1] + k_bins_edges[1:]) / 2
    
    P_k = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (k_flat >= k_bins_edges[i]) & (k_flat < k_bins_edges[i+1])
        if mask.sum() > 0:
            P_k[i] = power_flat[mask].mean()
    
    return k_bins, P_k


def load_model(checkpoint_path, device='cuda'):
    """모델 로드"""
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
    
    return model


def generate_samples(model, diffusion, params_normalized, n_samples=5, cfg_scale=3.0, device='cuda'):
    """파라미터로 샘플 생성"""
    samples = []
    params_torch = torch.from_numpy(params_normalized).float().to(device)
    
    for _ in range(n_samples):
        with torch.no_grad():
            sample = diffusion.ddim_sample(
                model,
                shape=(1, 1, 256, 256),
                cond=params_torch.unsqueeze(0),
                ddim_timesteps=50,
                cfg_scale=cfg_scale,
                progress=False
            )
        samples.append(sample[0, 0].cpu().numpy())
    
    return samples


def compute_power_spectrum_distance(real_image, gen_images):
    """파워 스펙트럼 거리 (χ²)"""
    # Real P(k)
    real_power_2d, k_grid = compute_power_spectrum_proper(real_image)
    k_bins, real_P_k = radial_average_proper(real_power_2d, k_grid)
    
    # Generated P(k) 평균
    gen_P_ks = []
    for gen_image in gen_images:
        gen_power_2d, _ = compute_power_spectrum_proper(gen_image)
        _, gen_P_k = radial_average_proper(gen_power_2d, k_grid)
        gen_P_ks.append(gen_P_k)
    
    gen_P_k_mean = np.mean(gen_P_ks, axis=0)
    gen_P_k_std = np.std(gen_P_ks, axis=0)
    
    # Chi-squared
    variance = gen_P_k_std**2 + 1e-10
    chi2 = np.sum((gen_P_k_mean - real_P_k)**2 / variance)
    
    return chi2


def compute_pixel_correlation(real_image, gen_images):
    """픽셀 상관계수"""
    correlations = []
    for gen_image in gen_images:
        corr = np.corrcoef(real_image.flatten(), gen_image.flatten())[0, 1]
        correlations.append(corr)
    
    return np.mean(correlations)


def compute_combined_score(real_image, gen_images, stats):
    """종합 점수 (여러 메트릭 조합)"""
    # 1. 파워 스펙트럼 χ²
    ps_chi2 = compute_power_spectrum_distance(real_image, gen_images)
    
    # 2. 픽셀 상관계수
    pixel_corr = compute_pixel_correlation(real_image, gen_images)
    
    # 3. Mean/Std 거리
    real_mean, real_std = real_image.mean(), real_image.std()
    gen_means = [g.mean() for g in gen_images]
    gen_stds = [g.std() for g in gen_images]
    mean_dist = abs(real_mean - np.mean(gen_means))
    std_dist = abs(real_std - np.mean(gen_stds))
    
    # 종합 점수 (낮을수록 좋음)
    score = ps_chi2 / 100 + (1 - pixel_corr) * 10 + mean_dist * 5 + std_dist * 5
    
    return score, {
        'ps_chi2': ps_chi2,
        'pixel_corr': pixel_corr,
        'mean_dist': mean_dist,
        'std_dist': std_dist,
    }


# ============================================================================
# Method 1: Grid Search
# ============================================================================

def grid_search_inference(real_image, model, diffusion, stats, device='cuda'):
    """Grid search로 파라미터 추정"""
    print("\n" + "=" * 80)
    print("Method 1: Grid Search")
    print("=" * 80)
    
    # Omega_m과 sigma_8의 물리적 범위
    omega_m_range = np.linspace(0.2, 0.4, 10)  # Lambda-CDM ~ 0.315
    sigma_8_range = np.linspace(0.7, 0.9, 10)  # Lambda-CDM ~ 0.811
    
    # 나머지 파라미터는 0으로 고정
    fixed_params = np.array([0.0, 0.0, 0.0, 0.0])
    
    # 정규화 통계
    params_min = stats['params_min']
    params_max = stats['params_max']
    
    results = []
    
    print(f"\nSearching {len(omega_m_range)} × {len(sigma_8_range)} = {len(omega_m_range) * len(sigma_8_range)} parameter combinations...")
    
    for omega_m in tqdm(omega_m_range, desc='Omega_m'):
        for sigma_8 in sigma_8_range:
            # 파라미터 구성 (원본 스케일)
            params_original = np.concatenate([[omega_m, sigma_8], fixed_params])
            
            # 정규화
            params_normalized = (params_original - params_min) / (params_max - params_min)
            params_normalized = np.clip(params_normalized, 0, 1)
            
            # 샘플 생성
            gen_samples = generate_samples(
                model, diffusion, params_normalized, 
                n_samples=3, cfg_scale=3.0, device=device
            )
            
            # 점수 계산
            score, metrics = compute_combined_score(real_image, gen_samples, stats)
            
            results.append({
                'omega_m': omega_m,
                'sigma_8': sigma_8,
                'score': score,
                'metrics': metrics,
            })
    
    # 최적 파라미터
    results = sorted(results, key=lambda x: x['score'])
    best = results[0]
    
    print(f"\n✓ Best parameters found:")
    print(f"  Omega_m: {best['omega_m']:.4f}")
    print(f"  sigma_8: {best['sigma_8']:.4f}")
    print(f"  Score: {best['score']:.4f}")
    print(f"  Metrics: {best['metrics']}")
    
    return results, best


# ============================================================================
# Method 2: Feature-based Ranking
# ============================================================================

def feature_based_ranking(real_image, model, diffusion, stats, n_candidates=20, device='cuda'):
    """Feature-based ranking (random sampling)"""
    print("\n" + "=" * 80)
    print("Method 2: Feature-based Ranking")
    print("=" * 80)
    
    params_min = stats['params_min']
    params_max = stats['params_max']
    
    results = []
    
    print(f"\nTesting {n_candidates} random parameter combinations...")
    
    for i in tqdm(range(n_candidates), desc='Sampling parameters'):
        # Random Omega_m, sigma_8
        omega_m = np.random.uniform(0.2, 0.4)
        sigma_8 = np.random.uniform(0.7, 0.9)
        
        # 나머지는 small random
        other_params = np.random.uniform(-0.1, 0.1, 4)
        
        params_original = np.concatenate([[omega_m, sigma_8], other_params])
        params_normalized = (params_original - params_min) / (params_max - params_min)
        params_normalized = np.clip(params_normalized, 0, 1)
        
        # 샘플 생성
        gen_samples = generate_samples(
            model, diffusion, params_normalized,
            n_samples=5, cfg_scale=3.0, device=device
        )
        
        # 점수
        score, metrics = compute_combined_score(real_image, gen_samples, stats)
        
        results.append({
            'omega_m': omega_m,
            'sigma_8': sigma_8,
            'params': params_original,
            'score': score,
            'metrics': metrics,
        })
    
    # 상위 5개
    results = sorted(results, key=lambda x: x['score'])
    
    print(f"\n✓ Top 5 candidates:")
    for i, r in enumerate(results[:5], 1):
        print(f"  {i}. Ωm={r['omega_m']:.4f}, σ8={r['sigma_8']:.4f}, Score={r['score']:.4f}")
    
    return results


# ============================================================================
# Method 3: Gradient-based Refinement
# ============================================================================

def gradient_based_refinement(real_image, model, diffusion, initial_params, stats, device='cuda'):
    """Gradient descent로 파라미터 미세 조정"""
    print("\n" + "=" * 80)
    print("Method 3: Gradient-based Refinement")
    print("=" * 80)
    
    params_min = stats['params_min']
    params_max = stats['params_max']
    
    # 정규화된 파라미터를 learnable로
    params_normalized_init = (initial_params - params_min) / (params_max - params_min)
    params_normalized_init = np.clip(params_normalized_init, 0, 1)
    
    # Omega_m, sigma_8만 optimize (나머지 고정)
    omega_m_init = params_normalized_init[0]
    sigma_8_init = params_normalized_init[1]
    
    real_torch = torch.from_numpy(real_image).float().to(device)
    
    def objective(x):
        """최적화 목적 함수"""
        omega_m_norm, sigma_8_norm = x
        
        # 전체 파라미터 구성
        params_norm = params_normalized_init.copy()
        params_norm[0] = omega_m_norm
        params_norm[1] = sigma_8_norm
        
        # 샘플 생성
        gen_samples = generate_samples(
            model, diffusion, params_norm,
            n_samples=3, cfg_scale=3.0, device=device
        )
        
        # 점수
        score, _ = compute_combined_score(real_image, gen_samples, stats)
        
        return score
    
    # 최적화
    print("\nOptimizing Omega_m and sigma_8...")
    result = minimize(
        objective,
        x0=[omega_m_init, sigma_8_init],
        method='Nelder-Mead',
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        options={'maxiter': 20, 'disp': True}
    )
    
    # 결과
    omega_m_opt_norm, sigma_8_opt_norm = result.x
    
    # 역정규화
    params_opt_norm = params_normalized_init.copy()
    params_opt_norm[0] = omega_m_opt_norm
    params_opt_norm[1] = sigma_8_opt_norm
    params_opt = params_opt_norm * (params_max - params_min) + params_min
    
    print(f"\n✓ Optimized parameters:")
    print(f"  Omega_m: {params_opt[0]:.4f}")
    print(f"  sigma_8: {params_opt[1]:.4f}")
    print(f"  Final score: {result.fun:.4f}")
    
    return params_opt, result.fun


# ============================================================================
# Corner Plot (Contour)
# ============================================================================

def plot_corner_plot(grid_results, true_params, best_params, gradient_params, save_path):
    """Corner plot - Omega_m vs sigma_8 likelihood (inferno colormap)"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 9))
    
    # Grid 데이터를 2D 배열로 변환
    omega_m_vals = np.array([r['omega_m'] for r in grid_results])
    sigma_8_vals = np.array([r['sigma_8'] for r in grid_results])
    scores = np.array([r['score'] for r in grid_results])
    
    # 2D grid 생성
    omega_m_unique = np.unique(omega_m_vals)
    sigma_8_unique = np.unique(sigma_8_vals)
    
    score_grid = np.zeros((len(sigma_8_unique), len(omega_m_unique)))
    for r in grid_results:
        i = np.where(sigma_8_unique == r['sigma_8'])[0][0]
        j = np.where(omega_m_unique == r['omega_m'])[0][0]
        score_grid[i, j] = r['score']
    
    # Likelihood로 변환 (score가 낮을수록 좋음 → likelihood는 높음)
    likelihood = np.exp(-score_grid)
    likelihood = likelihood / likelihood.max()
    
    # Contour plot (inferno colormap)
    contour = ax.contourf(omega_m_unique, sigma_8_unique, likelihood, 
                         levels=20, cmap='inferno', alpha=0.9)
    
    # Contour lines
    contour_lines = ax.contour(omega_m_unique, sigma_8_unique, likelihood,
                               levels=[0.1, 0.3, 0.5, 0.7, 0.9],
                               colors='white', linewidths=1.5, alpha=0.7)
    ax.clabel(contour_lines, inline=True, fontsize=9, fmt='%.1f')
    
    # Colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Normalized Likelihood', rotation=270, labelpad=20, fontsize=12)
    
    # True parameters (if known)
    if true_params is not None:
        ax.scatter(true_params[0], true_params[1], 
                  s=250, marker='*', c='cyan', edgecolor='white', linewidth=2.5,
                  label='True', zorder=10)
    
    # Best from grid search
    ax.scatter(best_params[0], best_params[1],
              s=180, marker='o', c='lime', edgecolor='white', linewidth=2,
              label='Best (Grid)', zorder=9)
    
    # Gradient optimized
    if gradient_params is not None:
        ax.scatter(gradient_params[0], gradient_params[1],
                  s=180, marker='s', c='yellow', edgecolor='white', linewidth=2,
                  label='Optimized (Gradient)', zorder=9)
    
    # Lambda-CDM reference
    ax.axvline(x=0.315, color='cyan', linestyle='--', linewidth=2, alpha=0.7)
    ax.axhline(y=0.811, color='cyan', linestyle='--', linewidth=2, alpha=0.7)
    ax.text(0.315, 0.92, 'Planck 2018', fontsize=11, color='white',
           ha='center', va='bottom', fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    ax.set_xlabel('$\\Omega_m$', fontsize=14, fontweight='bold')
    ax.set_ylabel('$\\sigma_8$', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5, color='white')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved corner plot: {save_path}")


def plot_inference_summary(real_image, best_gen_samples, true_params, estimated_params, save_path):
    """추정 결과 요약 플롯 (inferno colormap)"""
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 4, wspace=0.3)
    
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    
    # Real image
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(real_image, cmap='inferno', origin='lower', extent=extent)
    ax1.set_title('Real (Target)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('[Mpc/h]', fontsize=10)
    ax1.set_ylabel('[Mpc/h]', fontsize=10)
    
    # Best generated samples (3개)
    for i in range(min(3, len(best_gen_samples))):
        ax = fig.add_subplot(gs[i+1])
        ax.imshow(best_gen_samples[i], cmap='inferno', origin='lower', extent=extent)
        ax.set_title(f'Generated #{i+1}\n(Estimated params)', fontsize=12, fontweight='bold')
        ax.set_xlabel('[Mpc/h]', fontsize=10)
        ax.set_ylabel('[Mpc/h]', fontsize=10)
    
    # 파라미터 비교
    if true_params is not None:
        param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
        true_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, true_params)])
        est_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, estimated_params)])
        title = f'True: [{true_str}]\nEstimated: [{est_str}]'
    else:
        param_names = ['Ωm', 'σ8', 'ASN1', 'AAGN1', 'ASN2', 'AAGN2']
        est_str = ', '.join([f'{name}={val:.3f}' for name, val in zip(param_names, estimated_params)])
        title = f'Estimated: [{est_str}]'
    
    fig.suptitle(title, fontsize=11, y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved summary: {save_path}")


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/09_parameter_inference")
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
        batch_size=100,
        train_split=0.9,
        num_workers=0
    )
    
    images, params = next(iter(val_loader))
    
    # 테스트할 이미지 선택 (파라미터를 알고 있는 경우)
    test_idx = 0  # 첫 번째 이미지
    real_image = images[test_idx, 0].numpy()
    true_params_normalized = params[test_idx].numpy()
    
    # True parameters (역정규화)
    params_min = stats['params_min']
    params_max = stats['params_max']
    true_params_original = true_params_normalized * (params_max - params_min) + params_min
    
    print(f"\nTrue parameters (for validation):")
    param_names = ['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']
    for name, val in zip(param_names, true_params_original):
        print(f"  {name}: {val:.4f}")
    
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
    
    # ========================================================================
    # Method 1: Grid Search
    # ========================================================================
    grid_results, grid_best = grid_search_inference(
        real_image, model, diffusion, stats, device
    )
    
    grid_best_params = np.array([grid_best['omega_m'], grid_best['sigma_8'], 0, 0, 0, 0])
    
    # ========================================================================
    # Method 2: Feature-based Ranking
    # ========================================================================
    ranking_results = feature_based_ranking(
        real_image, model, diffusion, stats, n_candidates=30, device=device
    )
    
    ranking_best = ranking_results[0]
    ranking_best_params = ranking_best['params']
    
    # ========================================================================
    # Method 3: Gradient Refinement
    # ========================================================================
    gradient_params, gradient_score = gradient_based_refinement(
        real_image, model, diffusion, grid_best_params, stats, device
    )
    
    # ========================================================================
    # Corner Plot
    # ========================================================================
    print("\n" + "=" * 80)
    print("Creating Corner Plot...")
    print("=" * 80)
    
    plot_corner_plot(
        grid_results,
        true_params_original,
        grid_best_params,
        gradient_params,
        output_dir / 'corner_plot.png'
    )
    
    # ========================================================================
    # Summary Plot
    # ========================================================================
    print("\nCreating summary plot...")
    
    # Best estimated parameters로 샘플 생성
    params_normalized = (gradient_params - params_min) / (params_max - params_min)
    params_normalized = np.clip(params_normalized, 0, 1)
    
    best_gen_samples = generate_samples(
        model, diffusion, params_normalized,
        n_samples=3, cfg_scale=3.0, device=device
    )
    
    plot_inference_summary(
        real_image,
        best_gen_samples,
        true_params_original,
        gradient_params,
        output_dir / 'inference_summary.png'
    )
    
    # ========================================================================
    # Results Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("Parameter Inference Results")
    print("=" * 80)
    print(f"\nTrue parameters:")
    print(f"  Ωm = {true_params_original[0]:.4f}")
    print(f"  σ8 = {true_params_original[1]:.4f}")
    
    print(f"\nEstimated parameters:")
    print(f"  Method 1 (Grid):     Ωm = {grid_best_params[0]:.4f}, σ8 = {grid_best_params[1]:.4f}")
    print(f"  Method 2 (Ranking):  Ωm = {ranking_best_params[0]:.4f}, σ8 = {ranking_best_params[1]:.4f}")
    print(f"  Method 3 (Gradient): Ωm = {gradient_params[0]:.4f}, σ8 = {gradient_params[1]:.4f}")
    
    print(f"\nErrors:")
    print(f"  Grid:     ΔΩm = {abs(grid_best_params[0] - true_params_original[0]):.4f}, Δσ8 = {abs(grid_best_params[1] - true_params_original[1]):.4f}")
    print(f"  Ranking:  ΔΩm = {abs(ranking_best_params[0] - true_params_original[0]):.4f}, Δσ8 = {abs(ranking_best_params[1] - true_params_original[1]):.4f}")
    print(f"  Gradient: ΔΩm = {abs(gradient_params[0] - true_params_original[0]):.4f}, Δσ8 = {abs(gradient_params[1] - true_params_original[1]):.4f}")
    
    print(f"\n출력 디렉토리: {output_dir}")
    print(f"- corner_plot.png (Omega_m vs sigma_8 likelihood)")
    print(f"- inference_summary.png (Real vs Generated)")
    print("=" * 80)


if __name__ == "__main__":
    main()

