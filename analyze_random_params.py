"""
Random Parameters 분석 - inferno colormap
Lambda-CDM이 아닌 랜덤한 파라미터로 분석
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


def calculate_hmf_proper(original_density_map, log_density_map, percentile=95.0, 
                        min_pixels=4, morphology_filter=True):
    """물리적으로 개선된 HMF 계산"""
    log_threshold = np.percentile(log_density_map, percentile)
    thresholded_map = log_density_map > log_threshold
    
    if morphology_filter:
        thresholded_map = binary_erosion(thresholded_map, iterations=1)
        thresholded_map = binary_dilation(thresholded_map, iterations=1)
    
    labeled_array, num_features = label(thresholded_map)
    
    halo_masses = []
    for halo_id in range(1, num_features + 1):
        halo_mask = (labeled_array == halo_id)
        n_pixels = halo_mask.sum()
        
        if n_pixels < min_pixels:
            continue
        
        mass = np.sum(original_density_map[halo_mask])
        halo_masses.append(mass)
    
    return np.array(halo_masses), len(halo_masses)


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


def plot_power_spectrum(real_image, generated_samples, condition, save_path, stats):
    """파워 스펙트럼 플롯 (inferno)"""
    # 물리적 스케일
    box_size = BOX_SIZE
    n_pixels = N_PIXELS
    
    # Real 파워 스펙트럼
    real_power_2d, k_grid = compute_power_spectrum_proper(real_image)
    k_bins, real_P_k = radial_average_proper(real_power_2d, k_grid)
    
    # k를 물리적 단위로
    k_physical = k_bins
    
    # Generated 파워 스펙트럼들
    gen_P_ks = []
    for gen_image in generated_samples:
        gen_power_2d, _ = compute_power_spectrum_proper(gen_image)
        _, gen_P_k = radial_average_proper(gen_power_2d, k_grid)
        gen_P_ks.append(gen_P_k)
    
    gen_P_ks = np.array(gen_P_ks)
    gen_mean = gen_P_ks.mean(axis=0)
    gen_std = gen_P_ks.std(axis=0)
    
    # Figure
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.25)
    
    # 1. CAMELS Image (inferno)
    ax1 = fig.add_subplot(gs[0])
    extent = [0, box_size, 0, box_size]
    im = ax1.imshow(real_image, cmap='inferno', origin='lower', extent=extent)
    ax1.set_xlabel('[Mpc/h]', fontsize=12)
    ax1.set_ylabel('[Mpc/h]', fontsize=12)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('log$_{10}$(Density)', rotation=270, labelpad=20, fontsize=11)
    
    # 2. Power Spectrum
    ax2 = fig.add_subplot(gs[1])
    
    ax2.loglog(k_physical, real_P_k, 'b-', linewidth=2.5, 
              label=f'CAMELS (n=1)', alpha=0.9, zorder=10)
    
    ax2.loglog(k_physical, gen_mean, 'r-', linewidth=2.5,
              label=f'Generated (n={len(generated_samples)})', alpha=0.9, zorder=9)
    ax2.fill_between(k_physical, 
                     gen_mean - gen_std, 
                     gen_mean + gen_std,
                     color='r', alpha=0.2, label='Generated ±1σ', zorder=5)
    
    ax2.set_xlabel('$k$ [h Mpc$^{-1}$]', fontsize=13, fontweight='bold')
    ax2.set_ylabel('$P(k)$', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax2.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    
    # 파라미터 정보
    param_str = ', '.join([f'{val:.3f}' for val in condition])
    fig.suptitle(f'[{param_str}]', fontsize=11, y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def plot_hmf(real_image, generated_samples, save_path, stats, percentile=95.0):
    """HMF 플롯"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    map_area = BOX_SIZE ** 2
    
    # Real HMF
    real_original = denormalize_map(real_image, stats)
    real_log = np.log10(real_original + 1e-10)
    real_masses, real_num_halos = calculate_hmf_proper(
        real_original, real_log, percentile=percentile, 
        min_pixels=4, morphology_filter=True
    )
    
    print(f"\n  CAMELS: {real_num_halos} halos detected")
    
    # Generated HMF
    all_gen_masses = []
    num_halos_list = []
    
    for gen_image in generated_samples:
        gen_original = denormalize_map(gen_image, stats)
        gen_log = np.log10(gen_original + 1e-10)
        gen_masses, gen_num_halos = calculate_hmf_proper(
            gen_original, gen_log, percentile=percentile,
            min_pixels=4, morphology_filter=True
        )
        all_gen_masses.append(gen_masses)
        num_halos_list.append(gen_num_halos)
    
    avg_num_halos = np.mean(num_halos_list)
    print(f"  Generated: {avg_num_halos:.1f} halos (average)")
    
    # 1. HMF 히스토그램
    ax1 = axes[0]
    
    if len(real_masses) > 0:
        mass_min = real_masses.min()
        mass_max = real_masses.max()
        
        all_gen_combined = np.concatenate(all_gen_masses) if all_gen_masses else np.array([])
        if len(all_gen_combined) > 0:
            mass_min = min(mass_min, all_gen_combined.min())
            mass_max = max(mass_max, all_gen_combined.max())
        
        bins = np.logspace(np.log10(mass_min), np.log10(mass_max), 30)
        
        real_counts, _ = np.histogram(real_masses, bins=bins)
        real_density = real_counts / map_area
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
        ax1.loglog(bin_centers, real_density, 'b-', linewidth=2.5, 
                  marker='o', markersize=4, label='CAMELS', alpha=0.9, zorder=10)
        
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
    
    # 2. 누적 HMF
    ax2 = axes[1]
    
    if len(real_masses) > 0:
        sorted_real = np.sort(real_masses)[::-1]
        ax2.loglog(sorted_real, np.arange(1, len(sorted_real) + 1), 
                  'b-', linewidth=2.5, label='CAMELS', alpha=0.9, zorder=10)
    
    colors = plt.cm.Reds(np.linspace(0.3, 0.7, len(generated_samples)))
    for i, masses in enumerate(all_gen_masses):
        if len(masses) > 0:
            sorted_gen = np.sort(masses)[::-1]
            ax2.loglog(sorted_gen, np.arange(1, len(sorted_gen) + 1),
                      '-', color=colors[i], linewidth=1.2, alpha=0.3, 
                      label='Generated (individual)' if i == 0 else '')
    
    if len(all_gen_masses) > 0 and len(real_masses) > 0:
        all_masses = np.concatenate([real_masses] + all_gen_masses)
        mass_bins = np.logspace(np.log10(all_masses.min()), np.log10(all_masses.max()), 50)
        
        gen_cumulative = []
        for masses in all_gen_masses:
            if len(masses) > 0:
                N_greater_M = np.array([np.sum(masses > M) for M in mass_bins])
                gen_cumulative.append(N_greater_M)
        
        if gen_cumulative:
            gen_cumulative = np.array(gen_cumulative)
            gen_mean_N = gen_cumulative.mean(axis=0)
            gen_std_N = gen_cumulative.std(axis=0)
            
            mask = gen_mean_N > 0
            ax2.loglog(mass_bins[mask], gen_mean_N[mask], 
                      'r-', linewidth=2.5, label='Generated (mean)', alpha=0.9, zorder=9)
            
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


def save_samples_grid(generated_samples, condition, save_path):
    """샘플 그리드 (inferno)"""
    n_samples = len(generated_samples)
    n_cols = 5
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()
    
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    
    for i, gen_sample in enumerate(generated_samples):
        if i < len(axes):
            axes[i].imshow(gen_sample, cmap='inferno', origin='lower', extent=extent)
            axes[i].set_title(f'Generated #{i+1}', fontsize=10)
            axes[i].set_xlabel('[Mpc/h]', fontsize=8)
            axes[i].set_ylabel('[Mpc/h]', fontsize=8)
    
    for i in range(len(generated_samples), len(axes)):
        axes[i].axis('off')
    
    param_str = ', '.join([f'{val:.3f}' for val in condition])
    fig.suptitle(f'[{param_str}]', fontsize=12, y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"✓ Saved: {save_path}")


def main():
    """메인 함수 - 랜덤 파라미터"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/11_random_params_inferno")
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
    
    # 랜덤하게 하나 선택
    np.random.seed(42)  # 재현성
    random_idx = np.random.randint(0, len(images))
    
    real_image = images[random_idx, 0].numpy()
    random_condition = params[random_idx]
    
    # 파라미터 역정규화해서 출력
    params_min = stats['params_min']
    params_max = stats['params_max']
    condition_original = random_condition.numpy() * (params_max - params_min) + params_min
    
    print(f"\n{'='*80}")
    print(f"Randomly selected sample (index={random_idx})")
    print(f"{'='*80}")
    print(f"Parameters:")
    param_names = ['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']
    for name, val in zip(param_names, condition_original):
        print(f"  {name}: {val:.4f}")
    print(f"{'='*80}")
    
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
    
    # 10번 샘플링 (CFG=3.0)
    print(f"\n{'='*80}")
    print("Generating 10 samples with CFG=3.0...")
    print(f"{'='*80}")
    
    generated_samples = generate_multiple_samples(
        model, diffusion, random_condition, 
        num_samples=10, cfg_scale=3.0, device=device
    )
    
    # 파워 스펙트럼
    print("\n" + "=" * 80)
    print("Power Spectrum Analysis")
    print("=" * 80)
    plot_power_spectrum(
        real_image,
        generated_samples,
        random_condition,
        output_dir / 'power_spectrum.png',
        stats
    )
    
    # HMF
    print("\n" + "=" * 80)
    print("Halo Mass Function Analysis")
    print("=" * 80)
    plot_hmf(
        real_image,
        generated_samples,
        output_dir / 'hmf_comparison.png',
        stats,
        percentile=95.0
    )
    
    # 샘플 그리드
    print("\nSaving samples...")
    save_samples_grid(
        generated_samples,
        random_condition,
        output_dir / 'samples.png'
    )
    
    # NPZ 저장
    print("\nSaving NPZ...")
    data = {
        'camels_image': real_image,
        'condition': random_condition.numpy(),
        'param_names': np.array(['Omega_m', 'sigma_8', 'A_SN1', 'A_AGN1', 'A_SN2', 'A_AGN2']),
        'cfg_scale': 3.0,
        'num_samples': len(generated_samples),
        'box_size_Mpc_h': BOX_SIZE,
    }
    
    for i, sample in enumerate(generated_samples):
        data[f'generated_{i:02d}'] = sample
    
    np.savez_compressed(output_dir / 'random_params_samples.npz', **data)
    print(f"✓ Saved NPZ: {output_dir / 'random_params_samples.npz'}")
    
    print("\n" + "=" * 80)
    print("✅ 분석 완료!")
    print("=" * 80)
    print(f"Random sample index: {random_idx}")
    print(f"출력 디렉토리: {output_dir}")
    print(f"- power_spectrum.png (inferno)")
    print(f"- hmf_comparison.png")
    print(f"- samples.png (inferno, 10개)")
    print(f"- random_params_samples.npz")
    print("=" * 80)


if __name__ == "__main__":
    main()

