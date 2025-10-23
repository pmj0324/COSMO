"""
샘플 생성 + NPZ 저장 + 실제 데이터 비교
"""
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from utils import compute_power_spectrum, denormalize_maps, denormalize_params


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
    
    return samples


def save_samples_npz(samples, params, save_path, metadata=None):
    """
    생성된 샘플을 NPZ 파일로 저장
    
    Args:
        samples: (N, 1, 256, 256) or (N, 256, 256) generated samples
        params: (N, 6) cosmological parameters
        save_path: 저장 경로
        metadata: 추가 메타데이터 (dict)
    """
    if torch.is_tensor(samples):
        samples = samples.cpu().numpy()
    if torch.is_tensor(params):
        params = params.cpu().numpy()
    
    # Remove channel dimension if present
    if samples.ndim == 4:
        samples = samples[:, 0]
    
    # 기본 데이터
    save_dict = {
        'samples': samples,  # (N, 256, 256)
        'params': params,    # (N, 6)
    }
    
    # 메타데이터 추가
    if metadata:
        for key, value in metadata.items():
            save_dict[key] = value
    
    np.savez_compressed(save_path, **save_dict)
    print(f"✓ Saved to {save_path}")
    print(f"  - samples shape: {samples.shape}")
    print(f"  - params shape: {params.shape}")


def compare_with_real_data(
    generated_samples, 
    generated_params,
    real_samples,
    real_params,
    save_path=None,
    num_display=4
):
    """
    생성된 샘플과 실제 데이터 비교 시각화
    
    Args:
        generated_samples: (N, 256, 256) generated samples
        generated_params: (N, 6) parameters for generated samples
        real_samples: (M, 256, 256) real samples
        real_params: (M, 6) parameters for real samples
        save_path: 저장 경로
        num_display: 표시할 샘플 수
    """
    if torch.is_tensor(generated_samples):
        generated_samples = generated_samples.cpu().numpy()
    if torch.is_tensor(real_samples):
        real_samples = real_samples.cpu().numpy()
    if torch.is_tensor(generated_params):
        generated_params = generated_params.cpu().numpy()
    if torch.is_tensor(real_params):
        real_params = real_params.cpu().numpy()
    
    # Remove channel dimension if present
    if generated_samples.ndim == 4:
        generated_samples = generated_samples[:, 0]
    if real_samples.ndim == 4:
        real_samples = real_samples[:, 0]
    
    num_display = min(num_display, len(generated_samples), len(real_samples))
    
    # 각 생성 샘플에 대해 가장 유사한 파라미터를 가진 실제 샘플 찾기
    fig = plt.figure(figsize=(20, num_display * 5))
    gs = GridSpec(num_display, 5, figure=fig, hspace=0.3, wspace=0.3)
    
    for i in range(num_display):
        # 가장 유사한 파라미터 찾기 (유클리드 거리)
        gen_param = generated_params[i]
        distances = np.linalg.norm(real_params - gen_param, axis=1)
        closest_idx = np.argmin(distances)
        
        gen_sample = generated_samples[i]
        real_sample = real_samples[closest_idx]
        real_param = real_params[closest_idx]
        
        # 파워스펙트럼 계산
        k_gen, pk_gen = compute_power_spectrum(gen_sample)
        k_real, pk_real = compute_power_spectrum(real_sample)
        
        # 1. 생성된 샘플
        ax1 = fig.add_subplot(gs[i, 0])
        im1 = ax1.imshow(gen_sample, cmap='viridis')
        ax1.axis('off')
        ax1.set_title(f'Generated {i+1}', fontsize=12, fontweight='bold')
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        
        # 2. 실제 샘플
        ax2 = fig.add_subplot(gs[i, 1])
        im2 = ax2.imshow(real_sample, cmap='viridis')
        ax2.axis('off')
        ax2.set_title(f'Real (closest)', fontsize=12, fontweight='bold')
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        
        # 3. 차이 (Residual)
        ax3 = fig.add_subplot(gs[i, 2])
        residual = gen_sample - real_sample
        im3 = ax3.imshow(residual, cmap='RdBu_r', vmin=-np.abs(residual).max(), 
                        vmax=np.abs(residual).max())
        ax3.axis('off')
        ax3.set_title('Residual (Gen - Real)', fontsize=12, fontweight='bold')
        plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
        
        # 4. 파워스펙트럼 비교
        ax4 = fig.add_subplot(gs[i, 3])
        ax4.plot(k_gen, pk_gen, 'r-', label='Generated', linewidth=2, alpha=0.8)
        ax4.plot(k_real, pk_real, 'b--', label='Real', linewidth=2, alpha=0.8)
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_xlabel('k [Mpc/h]$^{-1}$', fontsize=10)
        ax4.set_ylabel('P(k)', fontsize=10)
        ax4.set_title('Power Spectrum', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
        
        # 5. 파라미터 비교
        ax5 = fig.add_subplot(gs[i, 4])
        param_names = ['Ωₘ', 'σ₈', 'Aₛₙ₁', 'Aₐ𝒈ₙ₁', 'Aₛₙ₂', 'Aₐ𝒈ₙ₂']
        x_pos = np.arange(len(param_names))
        width = 0.35
        
        ax5.bar(x_pos - width/2, gen_param, width, label='Generated', 
                alpha=0.8, color='red')
        ax5.bar(x_pos + width/2, real_param, width, label='Real', 
                alpha=0.8, color='blue')
        
        ax5.set_ylabel('Normalized Value', fontsize=10)
        ax5.set_title(f'Parameters\n(L2 dist: {distances[closest_idx]:.4f})', 
                     fontsize=12, fontweight='bold')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(param_names, fontsize=9, rotation=45)
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3, axis='y')
        ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    
    plt.suptitle('Generated vs Real Data Comparison', fontsize=16, fontweight='bold', y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"✓ Comparison saved to {save_path}")
    
    plt.close()


def find_matching_real_samples(generated_params, real_params, real_samples, top_k=1):
    """
    각 생성 파라미터에 대해 가장 유사한 실제 샘플 찾기
    
    Args:
        generated_params: (N, 6) generated parameters
        real_params: (M, 6) real parameters
        real_samples: (M, 256, 256) real samples
        top_k: 각 생성 샘플당 반환할 실제 샘플 수
        
    Returns:
        matched_samples: (N, top_k, 256, 256) matched real samples
        matched_params: (N, top_k, 6) matched real parameters
        distances: (N, top_k) L2 distances
    """
    if torch.is_tensor(generated_params):
        generated_params = generated_params.cpu().numpy()
    if torch.is_tensor(real_params):
        real_params = real_params.cpu().numpy()
    if torch.is_tensor(real_samples):
        real_samples = real_samples.cpu().numpy()
    
    if real_samples.ndim == 4:
        real_samples = real_samples[:, 0]
    
    N = len(generated_params)
    matched_samples = np.zeros((N, top_k, 256, 256))
    matched_params = np.zeros((N, top_k, 6))
    distances = np.zeros((N, top_k))
    
    for i in range(N):
        gen_param = generated_params[i]
        dists = np.linalg.norm(real_params - gen_param, axis=1)
        top_indices = np.argsort(dists)[:top_k]
        
        matched_samples[i] = real_samples[top_indices]
        matched_params[i] = real_params[top_indices]
        distances[i] = dists[top_indices]
    
    return matched_samples, matched_params, distances


def generate_comparison_grid(
    generated_samples,
    generated_params,
    matched_real_samples,
    matched_real_params,
    distances,
    save_path=None,
    num_display=8
):
    """
    생성 샘플과 매칭된 실제 샘플을 그리드로 비교
    """
    if torch.is_tensor(generated_samples):
        generated_samples = generated_samples.cpu().numpy()
    if generated_samples.ndim == 4:
        generated_samples = generated_samples[:, 0]
    
    num_display = min(num_display, len(generated_samples))
    
    fig, axes = plt.subplots(num_display, 2, figsize=(8, num_display * 4))
    if num_display == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_display):
        # 생성된 샘플
        ax_gen = axes[i, 0]
        im_gen = ax_gen.imshow(generated_samples[i], cmap='viridis')
        ax_gen.axis('off')
        param_str = ', '.join([f'{p:.2f}' for p in generated_params[i][:3]])
        ax_gen.set_title(f'Generated {i+1}\n[{param_str}...]', fontsize=10)
        plt.colorbar(im_gen, ax=ax_gen, fraction=0.046, pad=0.04)
        
        # 매칭된 실제 샘플
        ax_real = axes[i, 1]
        im_real = ax_real.imshow(matched_real_samples[i, 0], cmap='viridis')
        ax_real.axis('off')
        param_str = ', '.join([f'{p:.2f}' for p in matched_real_params[i, 0][:3]])
        ax_real.set_title(f'Real (L2={distances[i, 0]:.3f})\n[{param_str}...]', fontsize=10)
        plt.colorbar(im_real, ax=ax_real, fraction=0.046, pad=0.04)
    
    plt.suptitle('Generated vs Matched Real Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"✓ Grid comparison saved to {save_path}")
    
    plt.close()


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 경로 설정
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs/checkpoint_best.pt")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/03_comparison_with_real")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    npz_dir = Path("/home/work/Cosmology/COSMO/generated_npz")
    npz_dir.mkdir(exist_ok=True, parents=True)
    
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    stats_path = data_dir / "normalization_stats.npy"
    
    # 모델 로드
    model, diffusion, checkpoint = load_model(checkpoint_path, device)
    
    # 실제 데이터 로드
    print("\n" + "=" * 80)
    print("실제 데이터 로드")
    print("=" * 80)
    real_params_normalized = np.load(data_dir / "params_normalized.npy")
    real_maps_normalized = np.load(data_dir / "maps_normalized.npy")
    print(f"✓ Real data loaded: {len(real_params_normalized)} samples")
    
    # 테스트용 파라미터 선택
    print("\n" + "=" * 80)
    print("1. 랜덤 파라미터로 샘플 생성 및 NPZ 저장")
    print("=" * 80)
    
    num_samples = 16
    indices = np.random.choice(len(real_params_normalized), num_samples, replace=False)
    test_params = torch.FloatTensor(real_params_normalized[indices])
    
    # CFG scale별 생성
    cfg_scales = [1.5, 2.0, 3.0]
    
    for cfg_scale in cfg_scales:
        print(f"\n▶ CFG scale: {cfg_scale}")
        
        # 샘플 생성
        generated_samples = generate_samples(
            model, diffusion, test_params,
            cfg_scale=cfg_scale, ddim_steps=50, device=device
        )
        
        # NPZ 저장
        metadata = {
            'cfg_scale': cfg_scale,
            'ddim_steps': 50,
            'epoch': checkpoint['epoch'],
            'val_loss': checkpoint['val_loss'],
            'model_type': 'SimpleUNet',
            'base_channels': 128,
        }
        
        npz_path = npz_dir / f"generated_cfg{cfg_scale}_n{num_samples}.npz"
        save_samples_npz(
            generated_samples, 
            test_params, 
            npz_path, 
            metadata=metadata
        )
        
        # 매칭된 실제 샘플 찾기
        matched_real_samples, matched_real_params, distances = find_matching_real_samples(
            test_params.numpy(),
            real_params_normalized,
            real_maps_normalized,
            top_k=1
        )
        
        print(f"  Average L2 distance to closest real sample: {distances.mean():.4f}")
        
        # 비교 시각화 1: 상세 비교
        compare_with_real_data(
            generated_samples.cpu().numpy()[:, 0],
            test_params.numpy(),
            real_maps_normalized,
            real_params_normalized,
            save_path=output_dir / f"detailed_comparison_cfg{cfg_scale}.png",
            num_display=4
        )
        
        # 비교 시각화 2: 그리드 비교
        generate_comparison_grid(
            generated_samples,
            test_params.numpy(),
            matched_real_samples,
            matched_real_params,
            distances,
            save_path=output_dir / f"grid_comparison_cfg{cfg_scale}.png",
            num_display=8
        )
    
    print("\n" + "=" * 80)
    print("2. 실제 데이터의 파라미터로 샘플 생성 (재현성 테스트)")
    print("=" * 80)
    
    # 실제 데이터에서 몇 개 선택
    real_test_indices = np.random.choice(len(real_params_normalized), 8, replace=False)
    real_test_params = torch.FloatTensor(real_params_normalized[real_test_indices])
    real_test_maps = real_maps_normalized[real_test_indices]
    
    # 같은 파라미터로 샘플 생성
    generated_from_real_params = generate_samples(
        model, diffusion, real_test_params,
        cfg_scale=2.0, ddim_steps=100, device=device
    )
    
    # NPZ 저장
    npz_path = npz_dir / "generated_from_real_params.npz"
    save_samples_npz(
        generated_from_real_params,
        real_test_params,
        npz_path,
        metadata={
            'cfg_scale': 2.0,
            'ddim_steps': 100,
            'note': 'Generated from real data parameters',
            'real_indices': real_test_indices
        }
    )
    
    # 실제 데이터와 비교
    fig, axes = plt.subplots(8, 3, figsize=(12, 32))
    
    for i in range(8):
        gen_sample = generated_from_real_params[i, 0].cpu().numpy()
        real_sample = real_test_maps[i]
        
        # 파워스펙트럼
        k_gen, pk_gen = compute_power_spectrum(gen_sample)
        k_real, pk_real = compute_power_spectrum(real_sample)
        
        # 생성
        axes[i, 0].imshow(gen_sample, cmap='viridis')
        axes[i, 0].axis('off')
        axes[i, 0].set_title(f'Generated {i+1}', fontsize=10)
        
        # 실제
        axes[i, 1].imshow(real_sample, cmap='viridis')
        axes[i, 1].axis('off')
        axes[i, 1].set_title(f'Real {i+1}', fontsize=10)
        
        # 파워스펙트럼
        axes[i, 2].plot(k_gen, pk_gen, 'r-', label='Generated', linewidth=2)
        axes[i, 2].plot(k_real, pk_real, 'b--', label='Real', linewidth=2)
        axes[i, 2].set_xscale('log')
        axes[i, 2].set_yscale('log')
        axes[i, 2].set_xlabel('k', fontsize=9)
        axes[i, 2].set_ylabel('P(k)', fontsize=9)
        axes[i, 2].legend(fontsize=8)
        axes[i, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Same Parameters: Generated vs Real', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "same_params_comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Same parameters comparison saved")
    
    print("\n" + "=" * 80)
    print("3. NPZ 파일 재로드 테스트")
    print("=" * 80)
    
    # 저장된 NPZ 파일 중 하나 로드
    test_npz = npz_dir / "generated_cfg2.0_n16.npz"
    loaded = np.load(test_npz)
    
    print(f"✓ Loaded from {test_npz.name}")
    print(f"  Keys: {list(loaded.keys())}")
    print(f"  samples shape: {loaded['samples'].shape}")
    print(f"  params shape: {loaded['params'].shape}")
    print(f"  cfg_scale: {loaded['cfg_scale']}")
    print(f"  ddim_steps: {loaded['ddim_steps']}")
    print(f"  epoch: {loaded['epoch']}")
    
    print("\n" + "=" * 80)
    print("✓ All tasks completed successfully!")
    print("=" * 80)
    print(f"\n📁 Generated files:")
    print(f"  NPZ files: {npz_dir}")
    for npz_file in sorted(npz_dir.glob("*.npz")):
        size_mb = npz_file.stat().st_size / 1024 / 1024
        print(f"    - {npz_file.name} ({size_mb:.2f} MB)")
    
    print(f"\n  Comparison plots: {output_dir}")
    for plot_file in sorted(output_dir.glob("*.png")):
        print(f"    - {plot_file.name}")


if __name__ == "__main__":
    main()

