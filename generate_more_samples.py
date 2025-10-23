"""
학습된 모델로 더 많은 샘플 생성 및 plots 폴더에 저장
"""
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from utils import visualize_samples, check_gaussian_distribution, compute_power_spectrum, compare_power_spectra


def load_model(checkpoint_path, device='cuda'):
    """체크포인트에서 모델 로드"""
    model = UNet(
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=128,
        channel_mults=(1, 2, 4, 8),
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    diffusion = GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    print(f"✓ Model loaded from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model, diffusion, checkpoint


@torch.no_grad()
def generate_samples(model, diffusion, params, cfg_scale=2.0, ddim_steps=50, device='cuda'):
    """조건부 샘플 생성"""
    model.eval()
    
    if params.ndim == 1:
        params = params.unsqueeze(0)
    
    params = params.to(device)
    batch_size = params.shape[0]
    
    print(f"Generating {batch_size} samples with CFG scale {cfg_scale}...")
    samples = diffusion.ddim_sample(
        model,
        shape=(batch_size, 1, 256, 256),
        cond=params,
        ddim_timesteps=ddim_steps,
        cfg_scale=cfg_scale,
        progress=True
    )
    
    print("✓ Generation complete!")
    return samples


def visualize_grid(samples, params=None, save_path=None, title="Generated Samples"):
    """샘플을 그리드로 시각화"""
    if torch.is_tensor(samples):
        samples = samples.cpu().numpy()
    
    if samples.ndim == 4:
        samples = samples[:, 0]
    
    num_samples = len(samples)
    ncols = 4
    nrows = (num_samples + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
    if nrows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(nrows * ncols):
        row = i // ncols
        col = i % ncols
        ax = axes[row, col]
        
        if i < num_samples:
            im = ax.imshow(samples[i], cmap='viridis')
            ax.axis('off')
            
            if params is not None:
                param_str = ', '.join([f'{p:.2f}' for p in params[i][:3]])
                ax.set_title(f'S{i+1}: [{param_str}...]', fontsize=8)
            else:
                ax.set_title(f'Sample {i+1}', fontsize=10)
            
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis('off')
    
    plt.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    plt.close()


def compare_samples_different_cfg(model, diffusion, params, device='cuda'):
    """다양한 CFG scale로 샘플 비교"""
    cfg_scales = [1.0, 2.0, 3.0, 5.0]
    
    fig, axes = plt.subplots(len(params), len(cfg_scales), figsize=(len(cfg_scales) * 3, len(params) * 3))
    
    for i, param in enumerate(params):
        for j, cfg_scale in enumerate(cfg_scales):
            print(f"Generating sample {i+1} with CFG={cfg_scale}")
            sample = generate_samples(
                model, diffusion, param.unsqueeze(0),
                cfg_scale=cfg_scale, ddim_steps=50, device=device
            )
            
            ax = axes[i, j] if len(params) > 1 else axes[j]
            im = ax.imshow(sample[0, 0].cpu().numpy(), cmap='viridis')
            ax.axis('off')
            
            if i == 0:
                ax.set_title(f'CFG={cfg_scale}', fontsize=12)
            
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    return fig


def visualize_power_spectra(samples, save_path=None, title="Power Spectra"):
    """생성된 샘플들의 파워스펙트럼 시각화"""
    if torch.is_tensor(samples):
        samples = samples.cpu().numpy()
    
    if samples.ndim == 4:
        samples = samples[:, 0]
    
    plt.figure(figsize=(10, 6))
    
    # 여러 샘플의 파워스펙트럼 계산
    for i in range(min(len(samples), 10)):
        k, pk = compute_power_spectrum(samples[i])
        plt.plot(k, pk, alpha=0.5, linewidth=1)
    
    # 평균 파워스펙트럼
    all_pks = []
    for i in range(min(len(samples), 20)):
        k, pk = compute_power_spectrum(samples[i])
        all_pks.append(pk)
    
    mean_pk = np.mean(all_pks, axis=0)
    std_pk = np.std(all_pks, axis=0)
    
    plt.plot(k, mean_pk, 'r-', linewidth=3, label='Mean', zorder=10)
    plt.fill_between(k, mean_pk - std_pk, mean_pk + std_pk, 
                     alpha=0.3, color='red', label='±1σ')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('k [Mpc/h]$^{-1}$', fontsize=12)
    plt.ylabel('P(k)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    plt.close()


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 경로 설정
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs/checkpoint_best.pt")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/02_generated_samples")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    
    # 모델 로드
    model, diffusion, checkpoint = load_model(checkpoint_path, device)
    
    # 데이터 로드
    params_normalized = np.load(data_dir / "params_normalized.npy")
    maps_normalized = np.load(data_dir / "maps_normalized.npy")
    
    print("\n" + "=" * 80)
    print("1. 다양한 CFG scale로 샘플 생성")
    print("=" * 80)
    
    # 랜덤 파라미터 선택
    num_test = 16
    indices = np.random.choice(len(params_normalized), num_test, replace=False)
    test_params = torch.FloatTensor(params_normalized[indices])
    
    # 여러 CFG scale로 샘플 생성
    cfg_scales = [1.0, 1.5, 2.0, 3.0, 5.0]
    
    for cfg_scale in cfg_scales:
        print(f"\n▶ CFG scale: {cfg_scale}")
        samples = generate_samples(
            model, diffusion, test_params,
            cfg_scale=cfg_scale, ddim_steps=50, device=device
        )
        
        # 그리드 시각화
        visualize_grid(
            samples,
            params=test_params.numpy(),
            save_path=output_dir / f"samples_cfg_{cfg_scale:.1f}.png",
            title=f"Generated Samples (CFG scale = {cfg_scale})"
        )
    
    print("\n" + "=" * 80)
    print("2. 특정 파라미터로 다중 샘플 생성 (다양성 확인)")
    print("=" * 80)
    
    # 같은 파라미터로 여러 샘플 생성 (stochastic variation)
    single_param = torch.FloatTensor(params_normalized[0]).unsqueeze(0).repeat(16, 1)
    
    samples_same_param = generate_samples(
        model, diffusion, single_param,
        cfg_scale=2.0, ddim_steps=50, device=device
    )
    
    visualize_grid(
        samples_same_param,
        save_path=output_dir / "diversity_same_parameters.png",
        title="Sample Diversity (Same Parameters)"
    )
    
    print("\n" + "=" * 80)
    print("3. CFG scale 비교 시각화")
    print("=" * 80)
    
    # 3개 파라미터로 CFG 비교
    compare_params = torch.FloatTensor(params_normalized[indices[:3]])
    fig = compare_samples_different_cfg(model, diffusion, compare_params, device)
    fig.savefig(output_dir / "cfg_scale_comparison.png", dpi=200, bbox_inches='tight')
    print(f"✓ Saved to {output_dir / 'cfg_scale_comparison.png'}")
    plt.close(fig)
    
    print("\n" + "=" * 80)
    print("4. 파워스펙트럼 분석")
    print("=" * 80)
    
    # 더 많은 샘플 생성 (파워스펙트럼 분석용)
    num_ps_samples = 32
    ps_indices = np.random.choice(len(params_normalized), num_ps_samples, replace=False)
    ps_params = torch.FloatTensor(params_normalized[ps_indices])
    
    print("Generating samples for power spectrum analysis...")
    ps_samples = generate_samples(
        model, diffusion, ps_params,
        cfg_scale=2.0, ddim_steps=50, device=device
    )
    
    # 생성된 샘플의 파워스펙트럼
    visualize_power_spectra(
        ps_samples,
        save_path=output_dir / "power_spectrum_generated.png",
        title="Power Spectra of Generated Samples"
    )
    
    # 실제 데이터의 파워스펙트럼
    real_samples = maps_normalized[ps_indices]
    visualize_power_spectra(
        real_samples,
        save_path=output_dir / "power_spectrum_real.png",
        title="Power Spectra of Real Data"
    )
    
    # 비교
    compare_power_spectra(
        real_samples, 
        ps_samples.cpu().numpy()[:, 0],
        save_path=output_dir / "power_spectrum_comparison.png"
    )
    
    print("\n" + "=" * 80)
    print("5. 특정 cosmological parameter 범위별 샘플")
    print("=" * 80)
    
    # Parameter range별로 샘플 생성
    # 예: Omega_m이 낮은 것, 중간, 높은 것
    param_stats = np.load(data_dir / "normalization_stats.npy", allow_pickle=True).item()
    
    # Omega_m 기준으로 정렬
    omega_m_values = params_normalized[:, 0]
    
    # 낮은/중간/높은 Omega_m
    low_indices = np.argsort(omega_m_values)[:8]
    mid_indices = np.argsort(np.abs(omega_m_values - np.median(omega_m_values)))[:8]
    high_indices = np.argsort(omega_m_values)[-8:]
    
    for name, idx_list in [("low_omega_m", low_indices), 
                            ("mid_omega_m", mid_indices), 
                            ("high_omega_m", high_indices)]:
        print(f"\nGenerating samples for {name}...")
        range_params = torch.FloatTensor(params_normalized[idx_list])
        range_samples = generate_samples(
            model, diffusion, range_params,
            cfg_scale=2.0, ddim_steps=50, device=device
        )
        
        visualize_grid(
            range_samples,
            params=range_params.numpy(),
            save_path=output_dir / f"samples_{name}.png",
            title=f"Generated Samples ({name.replace('_', ' ').title()})"
        )
    
    print("\n" + "=" * 80)
    print("6. 고해상도 샘플 시각화 (개별)")
    print("=" * 80)
    
    # 6개의 고퀄리티 개별 샘플
    showcase_indices = np.random.choice(len(params_normalized), 6, replace=False)
    showcase_params = torch.FloatTensor(params_normalized[showcase_indices])
    showcase_samples = generate_samples(
        model, diffusion, showcase_params,
        cfg_scale=2.5, ddim_steps=100, device=device
    )
    
    for i, sample in enumerate(showcase_samples):
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        im = ax.imshow(sample[0].cpu().numpy(), cmap='viridis')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        param_str = ', '.join([f'{p:.3f}' for p in showcase_params[i].numpy()])
        plt.title(f'High Quality Sample {i+1}\nParams: [{param_str}]', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(output_dir / f"showcase_sample_{i+1:02d}.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved showcase sample {i+1}")
    
    print("\n" + "=" * 80)
    print("✓ All samples generated successfully!")
    print(f"✓ Results saved to {output_dir}")
    print("=" * 80)
    
    # Summary
    print("\n📊 Generated files:")
    for file in sorted(output_dir.glob("*.png")):
        print(f"  - {file.name}")


if __name__ == "__main__":
    main()

