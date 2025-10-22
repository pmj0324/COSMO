"""
유틸리티 함수들
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats


def denormalize_maps(maps_normalized, stats_path):
    """
    정규화된 maps를 원래 스케일로 복원
    
    Args:
        maps_normalized: (N, H, W) or (N, 1, H, W) normalized maps
        stats_path: normalization_stats.npy 파일 경로
        
    Returns:
        maps_original: original scale maps
    """
    stats = np.load(stats_path, allow_pickle=True).item()
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    
    # Remove channel dimension if present
    if maps_normalized.ndim == 4:
        maps_normalized = maps_normalized[:, 0]
    
    # Denormalize from [-1, 1]
    maps_log = (maps_normalized + 1) / 2 * (maps_max - maps_min) + maps_min
    
    # Reverse log scale
    maps_original = 10 ** maps_log - 1e-10
    
    return maps_original


def denormalize_params(params_normalized, stats_path):
    """
    정규화된 params를 원래 스케일로 복원
    
    Args:
        params_normalized: (N, 6) normalized parameters
        stats_path: normalization_stats.npy 파일 경로
        
    Returns:
        params_original: original scale parameters
    """
    stats = np.load(stats_path, allow_pickle=True).item()
    params_min = stats['params_min']
    params_max = stats['params_max']
    
    # Denormalize from [0, 1]
    params_original = params_normalized * (params_max - params_min) + params_min
    
    return params_original


def check_gaussian_distribution(samples, title="Distribution Check"):
    """
    샘플들이 가우시안 분포를 따르는지 체크
    
    Args:
        samples: (N, ...) tensor or numpy array
        title: plot title
        
    Returns:
        stats_dict: dictionary with statistical tests
    """
    if torch.is_tensor(samples):
        samples = samples.cpu().numpy()
    
    samples_flat = samples.flatten()
    
    # Statistics
    mean = samples_flat.mean()
    std = samples_flat.std()
    
    # Normality test (Shapiro-Wilk for small samples, Anderson for large)
    if len(samples_flat) < 5000:
        stat, p_value = stats.shapiro(samples_flat[:5000])
        test_name = "Shapiro-Wilk"
    else:
        # Use random subsample for large datasets
        subsample = np.random.choice(samples_flat, 5000, replace=False)
        stat, p_value = stats.shapiro(subsample)
        test_name = "Shapiro-Wilk (subsample)"
    
    # Anderson-Darling test
    anderson_result = stats.anderson(samples_flat[:5000] if len(samples_flat) > 5000 else samples_flat)
    
    print(f"\n{title}")
    print("=" * 60)
    print(f"Mean: {mean:.6f}")
    print(f"Std:  {std:.6f}")
    print(f"\n{test_name} test:")
    print(f"  Statistic: {stat:.6f}")
    print(f"  p-value: {p_value:.6f}")
    print(f"  Gaussian? {'Yes (p > 0.05)' if p_value > 0.05 else 'No (p ≤ 0.05)'}")
    
    print(f"\nAnderson-Darling test:")
    print(f"  Statistic: {anderson_result.statistic:.6f}")
    print(f"  Critical values: {anderson_result.critical_values}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Histogram
    axes[0].hist(samples_flat, bins=100, density=True, alpha=0.7, edgecolor='black')
    
    # Overlay Gaussian
    x = np.linspace(samples_flat.min(), samples_flat.max(), 100)
    gaussian = stats.norm.pdf(x, mean, std)
    axes[0].plot(x, gaussian, 'r-', linewidth=2, label=f'N({mean:.2f}, {std:.2f}²)')
    axes[0].set_xlabel('Value')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Histogram vs Gaussian')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot
    stats.probplot(samples_flat, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot')
    axes[1].grid(True, alpha=0.3)
    
    # ECDF
    sorted_samples = np.sort(samples_flat)
    ecdf = np.arange(1, len(sorted_samples) + 1) / len(sorted_samples)
    theoretical_cdf = stats.norm.cdf(sorted_samples, mean, std)
    
    axes[2].plot(sorted_samples, ecdf, label='Empirical CDF')
    axes[2].plot(sorted_samples, theoretical_cdf, label='Theoretical CDF', linestyle='--')
    axes[2].set_xlabel('Value')
    axes[2].set_ylabel('CDF')
    axes[2].set_title('Empirical vs Theoretical CDF')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return {
        'mean': mean,
        'std': std,
        'test_name': test_name,
        'test_statistic': stat,
        'p_value': p_value,
        'anderson_statistic': anderson_result.statistic,
        'anderson_critical_values': anderson_result.critical_values,
        'is_gaussian': p_value > 0.05
    }


def visualize_samples(samples, params=None, save_path=None, num_display=8):
    """
    생성된 샘플들을 시각화
    
    Args:
        samples: (N, 1, H, W) or (N, H, W) generated samples
        params: (N, 6) optional parameters
        save_path: 저장 경로
        num_display: 표시할 샘플 수
    """
    if torch.is_tensor(samples):
        samples = samples.cpu().numpy()
    
    if samples.ndim == 4:
        samples = samples[:, 0]  # Remove channel dimension
    
    num_samples = min(len(samples), num_display)
    
    fig, axes = plt.subplots(2, num_samples // 2, figsize=(num_samples * 2, 4))
    axes = axes.flatten()
    
    for i in range(num_samples):
        im = axes[i].imshow(samples[i], cmap='viridis')
        axes[i].axis('off')
        
        if params is not None:
            param_str = ', '.join([f'{p:.3f}' for p in params[i]])
            axes[i].set_title(f'Sample {i+1}\n[{param_str}]', fontsize=8)
        else:
            axes[i].set_title(f'Sample {i+1}')
        
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def compute_power_spectrum(field, box_size=75.0):
    """
    2D 파워 스펙트럼 계산
    
    Args:
        field: (H, W) 2D field
        box_size: box size in Mpc/h
        
    Returns:
        k, Pk: wave numbers and power spectrum
    """
    if torch.is_tensor(field):
        field = field.cpu().numpy()
    
    # FFT
    field_mean = field.mean()
    field_centered = field - field_mean
    
    fft = np.fft.fft2(field_centered)
    power = np.abs(fft) ** 2
    
    # Wave numbers
    H, W = field.shape
    kx = np.fft.fftfreq(W, d=box_size/W) * 2 * np.pi
    ky = np.fft.fftfreq(H, d=box_size/H) * 2 * np.pi
    
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    k_grid = np.sqrt(kx_grid**2 + ky_grid**2)
    
    # Bin power spectrum
    k_bins = np.logspace(np.log10(k_grid[k_grid > 0].min()), 
                         np.log10(k_grid.max()), 
                         30)
    k_centers = (k_bins[:-1] + k_bins[1:]) / 2
    
    Pk = np.zeros(len(k_centers))
    
    for i in range(len(k_centers)):
        mask = (k_grid >= k_bins[i]) & (k_grid < k_bins[i+1])
        if mask.sum() > 0:
            Pk[i] = power[mask].mean()
    
    return k_centers, Pk


def compare_power_spectra(real_samples, generated_samples, save_path=None):
    """
    실제 데이터와 생성된 데이터의 파워 스펙트럼 비교
    
    Args:
        real_samples: (N, H, W) real samples
        generated_samples: (N, H, W) generated samples
        save_path: 저장 경로
    """
    if torch.is_tensor(real_samples):
        real_samples = real_samples.cpu().numpy()
    if torch.is_tensor(generated_samples):
        generated_samples = generated_samples.cpu().numpy()
    
    # 여러 샘플의 평균 파워 스펙트럼
    num_samples = min(len(real_samples), len(generated_samples), 10)
    
    real_pks = []
    gen_pks = []
    
    for i in range(num_samples):
        k, pk_real = compute_power_spectrum(real_samples[i])
        _, pk_gen = compute_power_spectrum(generated_samples[i])
        real_pks.append(pk_real)
        gen_pks.append(pk_gen)
    
    real_pk_mean = np.mean(real_pks, axis=0)
    real_pk_std = np.std(real_pks, axis=0)
    gen_pk_mean = np.mean(gen_pks, axis=0)
    gen_pk_std = np.std(gen_pks, axis=0)
    
    # Plot
    plt.figure(figsize=(10, 6))
    
    plt.plot(k, real_pk_mean, 'b-', label='Real', linewidth=2)
    plt.fill_between(k, real_pk_mean - real_pk_std, real_pk_mean + real_pk_std, 
                     alpha=0.3, color='blue')
    
    plt.plot(k, gen_pk_mean, 'r--', label='Generated', linewidth=2)
    plt.fill_between(k, gen_pk_mean - gen_pk_std, gen_pk_mean + gen_pk_std, 
                     alpha=0.3, color='red')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('k (Mpc/h)$^{-1}$')
    plt.ylabel('P(k)')
    plt.title('Power Spectrum Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # 가우시안 체크 테스트
    print("Testing Gaussian distribution check...")
    
    # 표준 가우시안
    gaussian_samples = np.random.randn(10000)
    check_gaussian_distribution(gaussian_samples, "Standard Gaussian N(0, 1)")
    plt.savefig("/Users/pmj0324/Sicence/cosmo/New/test_gaussian.png", dpi=150)
    print("\n✓ Test plot saved!")

