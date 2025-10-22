"""
학습된 모델로 샘플링 및 평가
"""
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from utils import visualize_samples, check_gaussian_distribution, denormalize_maps, denormalize_params


def load_model(checkpoint_path, device='cuda'):
    """
    체크포인트에서 모델 로드
    
    Args:
        checkpoint_path: 체크포인트 파일 경로
        device: device
        
    Returns:
        model, diffusion, checkpoint
    """
    # 모델 생성
    model = UNet(
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=128,
        channel_mults=(1, 2, 4, 8),
    )
    
    # 체크포인트 로드
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 디퓨전 프로세스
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
def generate_samples(
    model,
    diffusion,
    params,
    num_samples=16,
    cfg_scale=2.0,
    ddim_steps=50,
    device='cuda'
):
    """
    조건부 샘플 생성
    
    Args:
        model: UNet model
        diffusion: GaussianDiffusion
        params: (N, 6) parameters or single (6,) parameter
        num_samples: 생성할 샘플 수 (params가 단일일 때)
        cfg_scale: CFG scale
        ddim_steps: DDIM sampling steps
        device: device
        
    Returns:
        samples: (N, 1, 256, 256) generated samples
    """
    model.eval()
    
    # Parameters 처리
    if params.ndim == 1:
        # Single parameter -> repeat
        params = params.unsqueeze(0).repeat(num_samples, 1)
    
    params = params.to(device)
    batch_size = params.shape[0]
    
    # DDIM 샘플링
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


def main():
    """메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 경로
    checkpoint_path = Path("/Users/pmj0324/Sicence/cosmo/New/outputs/checkpoint_best.pt")
    output_dir = Path("/Users/pmj0324/Sicence/cosmo/New/inference_results")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    data_dir = Path("/Users/pmj0324/Sicence/cosmo/New/processed_data")
    stats_path = data_dir / "normalization_stats.npy"
    
    # 모델 로드
    model, diffusion, checkpoint = load_model(checkpoint_path, device)
    
    print("\n" + "=" * 80)
    print("샘플 생성")
    print("=" * 80)
    
    # 테스트 파라미터 로드
    params_normalized = np.load(data_dir / "params_normalized.npy")
    
    # 랜덤하게 몇 개 선택
    num_test = 8
    indices = np.random.choice(len(params_normalized), num_test, replace=False)
    test_params = torch.FloatTensor(params_normalized[indices])
    
    # 샘플 생성 (여러 CFG scale)
    cfg_scales = [1.0, 2.0, 4.0]
    
    for cfg_scale in cfg_scales:
        print(f"\nCFG scale: {cfg_scale}")
        
        samples = generate_samples(
            model, diffusion, test_params,
            cfg_scale=cfg_scale,
            ddim_steps=50,
            device=device
        )
        
        # 시각화
        visualize_samples(
            samples,
            params=test_params.numpy(),
            save_path=output_dir / f"samples_cfg{cfg_scale}.png",
            num_display=num_test
        )
    
    print("\n" + "=" * 80)
    print("가우시안 분포 체크")
    print("=" * 80)
    
    # 순수 노이즈에서 시작
    noise = torch.randn(1, 1, 256, 256).to(device)
    
    stats = check_gaussian_distribution(
        noise,
        title="Initial Noise Distribution"
    )
    plt.savefig(output_dir / "noise_gaussian_check.png", dpi=150)
    
    print(f"\n✓ Results saved to {output_dir}")


if __name__ == "__main__":
    main()

