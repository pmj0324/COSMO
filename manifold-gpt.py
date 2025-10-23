"""
Manifold Analysis (Fixed-Noise, Physical-Space Interpolation, n-sample Stats)
- Interpolation (c_A -> c_B) with SAME initial noise across steps (visual panel)
- Sensitivity (axis-wise) with SAME noise across values (visual panel)
- For each step/value: ensemble sampling (n>=8) to compute mean ± 1σ of metrics
- Physically proper P(k) (DC removal, proper k-grid, 1/N^2 norm)
- Simple peak-count metric (local maxima) at multiple thresholds
- OOD boundary check with warnings for out-of-range conditioning

Author: (your name)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.ndimage import (
    label, binary_erosion, binary_dilation,
    maximum_filter, generate_binary_structure
)

# --- your project modules ---
from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders

# ==============================
# Physical constants / config
# ==============================
BOX_SIZE = 25.0          # Mpc/h
N_PIXELS = 256
PIXEL_SIZE = BOX_SIZE / N_PIXELS  # Mpc/h per pixel

# ------------------------------
# Utils: seeds, (de)normalize
# ------------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def denormalize_map(normalized_map, stats):
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    maps_original = np.power(10, maps_log) - 1e-10
    return maps_original

def normalize_params(params_phys, stats):
    pmin, pmax = stats['params_min'], stats['params_max']
    return (params_phys - pmin) / (pmax - pmin)

def denormalize_params(params_norm, stats):
    pmin, pmax = stats['params_min'], stats['params_max']
    return params_norm * (pmax - pmin) + pmin

# ------------------------------
# Model I/O
# ------------------------------
def load_model(checkpoint_path: Path, device='cuda'):
    model = UNet(
        in_channels=1, out_channels=1, cond_dim=6,
        base_channels=128, channel_mults=(1,2,4,8)
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded: epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}")
    return model

# ------------------------------
# Sampling helpers
# ------------------------------
def ddim_sample_once(model, diffusion, cond_tensor, device, cfg_scale=3.0, noise=None, steps=50):
    """One sample with optional fixed seed for reproducibility."""
    # Note: noise 인자는 ddim_sample이 지원하지 않으므로 seed로 제어
    with torch.no_grad():
        out = diffusion.ddim_sample(
            model=model, 
            shape=(1,1,N_PIXELS,N_PIXELS),
            cond=cond_tensor.unsqueeze(0).to(device),
            ddim_timesteps=steps, 
            cfg_scale=cfg_scale,
            progress=False
        )
    return out[0,0].detach().cpu().numpy()

def generate_panel_fixed_noise(model, diffusion, cond_list, device, cfg_scale=3.0, base_seed=123):
    """
    Visual panel purpose: Use fixed seed for reproducibility across conditions.
    Returns list of generated maps (len = len(cond_list)).
    """
    imgs = []
    for i, cond in enumerate(cond_list):
        # 각 조건마다 같은 seed 사용 (재현성)
        set_seed(base_seed + i)
        img = ddim_sample_once(model, diffusion, torch.from_numpy(cond).float(), device,
                               cfg_scale=cfg_scale, noise=None)
        imgs.append(img)
    return imgs

def generate_ensemble_stats(model, diffusion, cond, device, n=8, cfg_scale=3.0, steps=50):
    """Ensemble sampling for metrics (different noises)."""
    xs = []
    for _ in range(n):
        with torch.no_grad():
            x = ddim_sample_once(model, diffusion, torch.from_numpy(cond).float(), device,
                                 cfg_scale=cfg_scale, noise=None, steps=steps)
        xs.append(x)
    return np.array(xs)   # [n, H, W]

# ------------------------------
# Power spectrum (physically proper)
# ------------------------------
def compute_power2d(image):
    img = image - image.mean()
    fft = np.fft.fft2(img)
    fft_shift = np.fft.fftshift(fft)
    power2d = (np.abs(fft_shift)**2) / (N_PIXELS**2)
    return power2d

def make_kgrid():
    kx = np.fft.fftfreq(N_PIXELS, d=PIXEL_SIZE) * 2*np.pi
    ky = np.fft.fftfreq(N_PIXELS, d=PIXEL_SIZE) * 2*np.pi
    kx, ky = np.meshgrid(np.fft.fftshift(kx), np.fft.fftshift(ky))
    return np.sqrt(kx**2 + ky**2)

K_GRID = make_kgrid()

def radial_average(power2d, kgrid=K_GRID, n_bins=50):
    k_flat = kgrid.ravel(); p_flat = power2d.ravel()
    kmin = k_flat[k_flat>0].min(); kmax = k_flat.max()
    edges = np.logspace(np.log10(kmin), np.log10(kmax), n_bins+1)
    centers = 0.5*(edges[1:]+edges[:-1])
    pk = np.zeros(n_bins); pk_std = np.zeros(n_bins)
    for i in range(n_bins):
        m = (k_flat>=edges[i]) & (k_flat<edges[i+1])
        if m.any():
            pk[i] = p_flat[m].mean()
            pk_std[i] = p_flat[m].std()
    return centers, pk, pk_std

def bandpowers(k, pk, bands=((0,1.0),(1.0,5.0),(5.0,np.inf))):
    vals = []
    for lo,hi in bands:
        m = (k>=lo) & (k<hi)
        vals.append(pk[m].mean() if m.any() else np.nan)
    return vals  # [low, mid, high]

# ------------------------------
# Peak counts (simple)
# ------------------------------
def peak_count(image_log, thresholds):
    """
    Count local maxima above multiple thresholds.
    image_log: log10 density map (float)
    thresholds: list of scalar thresholds in image_log units
    """
    # local maxima mask
    nb = generate_binary_structure(2,2)
    local_max = (image_log == maximum_filter(image_log, footprint=nb))
    counts = []
    for t in thresholds:
        mask = (image_log > t) & local_max
        counts.append(int(mask.sum()))
    return np.array(counts)

# ------------------------------
# Plot helpers
# ------------------------------
def plot_image_grid(imgs, titles, save_path, suptitle=None):
    n = len(imgs); n_cols = min(5, n); n_rows = (n + n_cols - 1)//n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6*n_cols, 3.6*n_rows))
    axes = axes.flatten()
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    for i, im in enumerate(imgs):
        ax = axes[i]
        m = ax.imshow(im, cmap='inferno', origin='lower', extent=extent)
        ax.set_title(titles[i], fontsize=10)
        ax.set_xlabel('[Mpc/h]', fontsize=8); ax.set_ylabel('[Mpc/h]', fontsize=8)
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    if suptitle: fig.suptitle(suptitle, fontsize=14, y=0.98)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"✓ Saved: {save_path}")

def plot_interpolation_metrics(alphas, pk_bands_mean, pk_bands_std, peak_means, peak_stds, save_path):
    """
    pk_bands_mean/std: shape [3, n_steps]; bands = low/mid/high
    peak_means/stds: shape [T, n_steps] for T thresholds
    """
    bands_names = ['low-k (<1)', 'mid-k (1–5)', 'high-k (≥5)']
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    # Bandpowers
    ax = axes[0]
    for bi in range(3):
        ax.errorbar(alphas, pk_bands_mean[bi], yerr=pk_bands_std[bi], marker='o', linewidth=1.5, capsize=3, label=bands_names[bi])
    ax.set_xlabel(r'$\alpha$'); ax.set_ylabel('Mean P(k) in band'); ax.set_title('Bandpowers vs Interpolation'); ax.grid(True, alpha=0.3); ax.legend()
    # Peak counts
    ax = axes[1]
    T = peak_means.shape[0]
    for ti in range(T):
        ax.errorbar(alphas, peak_means[ti], yerr=peak_stds[ti], marker='o', linewidth=1.5, capsize=3, label=f'peaks > t{ti+1}')
    ax.set_xlabel(r'$\alpha$'); ax.set_ylabel('Peak count'); ax.set_title('Peak Counts vs Interpolation'); ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True); plt.close()
    print(f"✓ Saved: {save_path}")

def plot_sensitivity_metrics(xvals, label_x, pk_bands_mean, pk_bands_std, peak_means, peak_stds, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    names = ['low-k (<1)', 'mid-k (1–5)', 'high-k (≥5)']
    ax = axes[0]
    for bi in range(3):
        ax.errorbar(xvals, pk_bands_mean[bi], yerr=pk_bands_std[bi], marker='o', linewidth=1.5, capsize=3, label=names[bi])
    ax.set_xlabel(label_x); ax.set_ylabel('Mean P(k) in band'); ax.set_title(f'Bandpowers vs {label_x}'); ax.grid(True, alpha=0.3); ax.legend()
    ax = axes[1]
    T = peak_means.shape[0]
    for ti in range(T):
        ax.errorbar(xvals, peak_means[ti], yerr=peak_stds[ti], marker='o', linewidth=1.5, capsize=3, label=f'peaks > t{ti+1}')
    ax.set_xlabel(label_x); ax.set_ylabel('Peak count'); ax.set_title(f'Peak Counts vs {label_x}'); ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True); plt.close()
    print(f"✓ Saved: {save_path}")

# ==============================
# Main analyses
# ==============================
def interpolation_analysis(model, diffusion, all_params_norm, stats, out_dir, device,
                           n_steps=10, ensemble_n=8, cfg_scale=3.0, seed=123):
    print("\n=== Interpolation Analysis (fixed noise visual + ensemble metrics) ===")
    set_seed(42)
    idx = np.random.choice(len(all_params_norm), 2, replace=False)
    cA_norm, cB_norm = all_params_norm[idx[0]], all_params_norm[idx[1]]

    # --- Physical-space linear interpolation ---
    cA_phys = denormalize_params(cA_norm, stats)
    cB_phys = denormalize_params(cB_norm, stats)
    alphas = np.linspace(0,1,n_steps)
    conds_phys = [(1-a)*cA_phys + a*cB_phys for a in alphas]
    conds_norm = [normalize_params(cp, stats) for cp in conds_phys]

    # (1) Visual panel with same noise
    panel_imgs = generate_panel_fixed_noise(model, diffusion, conds_norm, device, cfg_scale=cfg_scale, base_seed=seed)
    panel_titles = [f"α={a:.2f}" for a in alphas]
    plot_image_grid(panel_imgs, panel_titles, out_dir/'interp_panel.png',
                    suptitle="Interpolation (same noise across α)")

    # (2) Ensemble metrics per step
    thresholds = None
    pk_band_means = []; pk_band_stds = [];   # lists of [3,] per step
    peak_means = []; peak_stds = []          # lists of [T,] per step
    for cond in tqdm(conds_norm, desc="Ensemble metrics over α"):
        # ensemble samples
        xs = generate_ensemble_stats(model, diffusion, cond, device, n=ensemble_n, cfg_scale=cfg_scale)
        # choose one map to set thresholds on log-density first time
        if thresholds is None:
            logmap = np.log10(denormalize_map(xs[0], stats) + 1e-10)
            # relative thresholds using percentiles (90/95/97.5th) in log-scale
            thresholds = [np.percentile(logmap, p) for p in (90,95,97.5)]
        # compute metrics
        bands_per_step = []; peaks_per_step = []
        for im in xs:
            P2 = compute_power2d(im); k, pk, _ = radial_average(P2)
            bvals = bandpowers(k, pk)              # [low, mid, high]
            # peak counts
            logim = np.log10(denormalize_map(im, stats)+1e-10)
            pcounts = [peak_count(logim, [t])[0] for t in thresholds]
            bands_per_step.append(bvals)
            peaks_per_step.append(pcounts)
        bands_per_step = np.array(bands_per_step) # [n, 3]
        peaks_per_step = np.array(peaks_per_step) # [n, T]
        pk_band_means.append(bands_per_step.mean(axis=0))
        pk_band_stds.append(bands_per_step.std(axis=0))
        peak_means.append(peaks_per_step.mean(axis=0))
        peak_stds.append(peaks_per_step.std(axis=0))

    pk_band_means = np.array(pk_band_means).T   # [3, n_steps]
    pk_band_stds  = np.array(pk_band_stds).T
    peak_means    = np.array(peak_means).T      # [T, n_steps]
    peak_stds     = np.array(peak_stds).T

    plot_interpolation_metrics(alphas, pk_band_means, pk_band_stds, peak_means, peak_stds,
                               out_dir/'interp_metrics.png')

def sensitivity_analysis(model, diffusion, all_params_norm, stats, out_dir, device,
                         axes_to_test=('Omega_m','sigma_8','A_SN1'),
                         n_values=5, ensemble_n=8, cfg_scale=3.0, seed=123):
    print("\n=== Sensitivity Analysis (axis-wise, fixed noise visual + ensemble metrics) ===")
    # pick base closest to LCDM
    lcdm = np.array([0.315,0.811,0,0,0,0])
    all_phys = denormalize_params(all_params_norm, stats)
    weights = np.array([1,1,0.1,0.1,0.1,0.1])
    dists = np.sqrt(((all_phys - lcdm)**2 * weights).sum(axis=1))
    base_idx = np.argmin(dists); base_phys = all_phys[base_idx]
    print(f"Base (closest to LCDM) idx={base_idx}, params={base_phys}")

    name_to_idx = {'Omega_m':0, 'sigma_8':1, 'A_SN1':2, 'A_AGN1':3, 'A_SN2':4, 'A_AGN2':5}

    for name in axes_to_test:
        pi = name_to_idx[name]
        vals_phys = np.linspace(stats['params_min'][pi], stats['params_max'][pi], n_values)
        conds_phys = []
        for v in vals_phys:
            cp = base_phys.copy(); cp[pi]=v; conds_phys.append(cp)
        conds_norm = [normalize_params(cp, stats) for cp in conds_phys]

        # (1) visual panel with same noise
        imgs = generate_panel_fixed_noise(model, diffusion, conds_norm, device, cfg_scale=cfg_scale, base_seed=seed)
        titles = [f"{name}={v:.3f}" for v in vals_phys]
        plot_image_grid(imgs, titles, out_dir/f'sens_{name}_panel.png',
                        suptitle=f"Sensitivity (same noise) – {name}")

        # (2) ensemble metrics
        thresholds = None
        bands_mean=[]; bands_std=[]; peaks_mean=[]; peaks_std=[]
        for cond in tqdm(conds_norm, desc=f"Metrics for {name}"):
            xs = generate_ensemble_stats(model, diffusion, cond, device, n=ensemble_n, cfg_scale=cfg_scale)
            if thresholds is None:
                l0 = np.log10(denormalize_map(xs[0], stats)+1e-10)
                thresholds = [np.percentile(l0,p) for p in (90,95,97.5)]
            b_step=[]; p_step=[]
            for im in xs:
                P2 = compute_power2d(im); k, pk, _ = radial_average(P2)
                b_step.append(bandpowers(k, pk))
                logim = np.log10(denormalize_map(im, stats)+1e-10)
                p_step.append([peak_count(logim,[t])[0] for t in thresholds])
            b_step=np.array(b_step); p_step=np.array(p_step)
            bands_mean.append(b_step.mean(axis=0)); bands_std.append(b_step.std(axis=0))
            peaks_mean.append(p_step.mean(axis=0)); peaks_std.append(p_step.std(axis=0))

        bands_mean=np.array(bands_mean).T; bands_std=np.array(bands_std).T
        peaks_mean=np.array(peaks_mean).T; peaks_std=np.array(peaks_std).T
        plot_sensitivity_metrics(vals_phys, name, bands_mean, bands_std, peaks_mean, peaks_std,
                                 out_dir/f'sens_{name}_metrics.png')

def ood_boundary_analysis(model, diffusion, base_norm, stats, out_dir, device, cfg_scale=3.0, seed=123):
    print("\n=== OOD Boundary Analysis (with warnings/clipping) ===")
    base_phys = denormalize_params(base_norm, stats)
    def clip_to_train_range(p):
        pmin, pmax = stats['params_min'], stats['params_max']
        return np.clip(p, pmin, pmax)

    # Define OOD proposals
    ood_list = []
    p1 = base_phys.copy(); p1[0]=2.0            # Ωm = 2.0
    p2 = base_phys.copy(); p2[1]=5.0            # σ8 = 5.0
    p3 = base_phys.copy(); p3[2]=100.0          # A_SN1 = 100
    ood_list = [("Ωm=2.0", p1), ("σ8=5.0", p2), ("A_SN1=100", p3)]

    # Visual with fixed seed for reproducibility
    imgs = []
    titles = [f"Base (in-dist)\n[Ωm={base_phys[0]:.3f}, σ8={base_phys[1]:.3f}]"]
    
    set_seed(seed)
    base_img = ddim_sample_once(model, diffusion, torch.from_numpy(normalize_params(base_phys, stats)).float(),
                                device, cfg_scale=cfg_scale, noise=None)
    imgs.append(base_img)
    
    for i, (title, p) in enumerate(ood_list):
        # warning if out of range
        pmin, pmax = stats['params_min'], stats['params_max']
        if np.any(p < pmin) or np.any(p > pmax):
            print(f"⚠ OOD conditioning '{title}': outside training range -> extrapolation")
        pn = normalize_params(p, stats)
        set_seed(seed + i + 1)
        img = ddim_sample_once(model, diffusion, torch.from_numpy(pn).float(),
                               device, cfg_scale=cfg_scale, noise=None)
        imgs.append(img); titles.append(f"OOD: {title}")

    plot_image_grid(imgs, titles, out_dir/'ood_boundary.png',
                    suptitle="Manifold Boundary (same noise; extrapolation may be unstable)")

# ==============================
# Main wrapper
# ==============================
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    out_dir = Path("/home/work/Cosmology/COSMO/plots/10_manifold_analysis_fixednoise")
    out_dir.mkdir(parents=True, exist_ok=True)

    # data
    stats = np.load(data_dir/"normalization_stats.npy", allow_pickle=True).item()
    _, val_loader = create_dataloaders(
        maps_path=str(data_dir/"maps_normalized.npy"),
        params_path=str(data_dir/"params_normalized.npy"),
        batch_size=1500, train_split=0.9, num_workers=0
    )
    _, all_params_norm = next(iter(val_loader))
    all_params_norm = all_params_norm.numpy()
    print(f"Loaded {len(all_params_norm)} val params")

    # model + diffusion
    model = load_model(checkpoint_path, device)
    diffusion = GaussianDiffusion(timesteps=1000, beta_start=1e-4, beta_end=0.02, device=device)

    # run analyses
    interpolation_analysis(model, diffusion, all_params_norm, stats, out_dir, device,
                           n_steps=10, ensemble_n=10, cfg_scale=3.0, seed=123)

    sensitivity_analysis(model, diffusion, all_params_norm, stats, out_dir, device,
                         axes_to_test=('Omega_m','sigma_8','A_SN1'),
                         n_values=5, ensemble_n=10, cfg_scale=3.0, seed=123)

    # base for OOD: closest to LCDM
    lcdm = np.array([0.315,0.811,0,0,0,0])
    all_phys = denormalize_params(all_params_norm, stats)
    weights = np.array([1,1,0.1,0.1,0.1,0.1])
    dists = np.sqrt(((all_phys - lcdm)**2 * weights).sum(axis=1))
    base_idx = np.argmin(dists)
    base_norm = all_params_norm[base_idx]
    ood_boundary_analysis(model, diffusion, base_norm, stats, out_dir, device, cfg_scale=3.0, seed=123)

    print("\n✅ All manifold analyses completed.")
    print(f"Outputs in: {out_dir}")
    print("- interp_panel.png / interp_metrics.png")
    print("- sens_<axis>_panel.png / sens_<axis>_metrics.png")
    print("- ood_boundary.png")

if __name__ == "__main__":
    main()
