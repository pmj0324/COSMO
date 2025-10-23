import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.ndimage import label, binary_erosion, binary_dilation
import matplotlib.gridspec as gridspec

# 연구자님의 모듈 임포트
from model_simple import SimpleUNet as UNet
from diffusion import GaussianDiffusion
from dataset import create_dataloaders

# ============================================================================
# 물리적 상수 (기존 코드와 동일)
# ============================================================================
BOX_SIZE = 25.0  # Mpc/h
N_PIXELS = 256
PIXEL_SIZE = BOX_SIZE / N_PIXELS  # Mpc/h per pixel


# ============================================================================
# 헬퍼 함수 (기존 코드에서 가져옴)
# ============================================================================

def denormalize_map(normalized_map, stats):
    """정규화된 맵을 원본 스케일로 복원"""
    maps_min = stats['maps_min']
    maps_max = stats['maps_max']
    
    maps_log = (normalized_map + 1) / 2 * (maps_max - maps_min) + maps_min
    maps_original = np.power(10, maps_log) - 1e-10
    
    return maps_original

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

def generate_multiple_samples(model, diffusion, condition, num_samples=1, cfg_scale=3.0, device='cuda', desc="Sampling"):
    """같은 조건으로 여러 번 샘플링 (num_samples=1이면 1개)"""
    samples = []
    
    # num_samples=1일 때도 tqdm을 사용하되, 설명을 바꿈
    if num_samples == 1:
        iterator = range(1)
        if desc:
             print(f"  {desc} (1 sample)...")
    else:
        iterator = tqdm(range(num_samples), desc=f'{desc} (n={num_samples})')

    for _ in iterator:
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
    
    return samples if num_samples > 1 else samples[0]

def plot_single_map(ax, image, title, extent, cmap='viridis'):
    """단일 맵 플로팅 헬퍼"""
    im = ax.imshow(image, cmap=cmap, origin='lower', extent=extent)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('[Mpc/h]', fontsize=8)
    ax.set_ylabel('[Mpc/h]', fontsize=8)
    return im

def normalize_params(params_original, stats):
    """물리적 파라미터를 정규화된 파라미터로 변환"""
    params_min = stats['params_min']
    params_max = stats['params_max']
    return (params_original - params_min) / (params_max - params_min)

def denormalize_params(params_normalized, stats):
    """정규화된 파라미터를 물리적 파라미터로 변환"""
    params_min = stats['params_min']
    params_max = stats['params_max']
    return params_normalized * (params_max - params_min) + params_min


# ============================================================================
# 실험 2: 매니폴드 연속성 (보간)
# Manifold_Analysis_Workflow.md - [실험 2: Geodesic Test]
# ============================================================================

def run_interpolation_analysis(model, diffusion, all_params_normalized, stats, output_dir, device, n_steps=10):
    """
    두 개의 무작위 파라미터 사이를 보간(Interpolation)하여 
    매니폴드의 연속성을 시각화합니다.
    """
    print("\n" + "=" * 80)
    print("실험 2: 매니폴드 연속성 (보간) 분석")
    print("=" * 80)
    
    # 1. 무작위로 두 개의 파라미터(A, B) 선택
    np.random.seed(42) # 재현성을 위해 시드 고정
    indices = np.random.choice(len(all_params_normalized), 2, replace=False)
    c_A_norm = all_params_normalized[indices[0]]
    c_B_norm = all_params_normalized[indices[1]]

    # 2. 선형 보간 (Linear Interpolation)
    interpolated_conditions = []
    alphas = np.linspace(0, 1, n_steps)
    for alpha in alphas:
        c_interp = (1 - alpha) * c_A_norm + alpha * c_B_norm
        interpolated_conditions.append(torch.from_numpy(c_interp).float())

    # 3. 각 보간 단계별로 이미지 생성
    generated_images = []
    for i, cond in enumerate(interpolated_conditions):
        desc = f"Interpolation step {i+1}/{n_steps}"
        img = generate_multiple_samples(model, diffusion, cond, num_samples=1, cfg_scale=3.0, device=device, desc=desc)
        generated_images.append(img)

    # 4. 플롯 생성 (2x5 그리드)
    n_cols = 5
    n_rows = (n_steps + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3.5))
    axes = axes.flatten()
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    
    for i, img in enumerate(generated_images):
        plot_single_map(axes[i], img, f"Step {i+1}/{n_steps} (alpha={alphas[i]:.2f})", extent)

    for i in range(len(generated_images), len(axes)):
        axes[i].axis('off')

    c_A_phys = denormalize_params(c_A_norm, stats)
    c_B_phys = denormalize_params(c_B_norm, stats)
    
    title = f"Manifold Interpolation (Geodesic Test)\n"
    title += f"Start (c_A): [Om={c_A_phys[0]:.2f}, s8={c_A_phys[1]:.2f}, ...]\n"
    title += f"End (c_B):   [Om={c_B_phys[0]:.2f}, s8={c_B_phys[1]:.2f}, ...]"
    fig.suptitle(title, fontsize=14, y=1.05)
    
    plt.tight_layout()
    save_path = output_dir / "manifold_interpolation.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"\n✓ Saved Interpolation Plot: {save_path}")
    print("=" * 80)


# ============================================================================
# 실험 3: 매니폴드 축 학습 (민감도)
# Manifold_Analysis_Workflow.md - [실험 3: Tangent Space Test]
# ============================================================================

def run_sensitivity_analysis(model, diffusion, all_params_normalized, stats, output_dir, device, n_steps=5):
    """
    하나의 파라미터만 변경하며 매니폴드의 축(물리적 의미)을 학습했는지 테스트합니다.
    """
    print("\n" + "=" * 80)
    print("실험 3: 매니폴드 축 학습 (민감도) 분석")
    print("=" * 80)
    
    # 1. 기준(Base) 파라미터 선택 (Lambda-CDM과 유사한 샘플 사용)
    lambda_cdm = np.array([0.315, 0.811, 0.0, 0.0, 0.0, 0.0]) # A_SN, A_AGN은 0으로 가정
    all_params_phys = denormalize_params(all_params_normalized, stats)
    
    weights = np.array([1.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    distances = np.sqrt(np.sum(weights * (all_params_phys - lambda_cdm)**2, axis=1))
    base_idx = np.argmin(distances)
    
    c_base_norm = all_params_normalized[base_idx]
    c_base_phys = all_params_phys[base_idx]
    
    print(f"Base parameter (closest to LCDM, idx={base_idx}):")
    print(f"  [Om={c_base_phys[0]:.3f}, s8={c_base_phys[1]:.3f}, A_SN1={c_base_phys[2]:.3f}, A_AGN1={c_base_phys[3]:.3f}, ...]")

    # 2. 테스트할 파라미터 축 정의
    # (파라미터 인덱스, 이름, 테스트할 물리적 값)
    param_axes_to_test = [
        (0, "Omega_m", np.linspace(stats['params_min'][0], stats['params_max'][0], n_steps)),
        (1, "sigma_8", np.linspace(stats['params_min'][1], stats['params_max'][1], n_steps)),
        (2, "A_SN1",   np.linspace(stats['params_min'][2], stats['params_max'][2], n_steps)),
    ]

    extent = [0, BOX_SIZE, 0, BOX_SIZE]

    for param_idx, param_name, param_values_phys in param_axes_to_test:
        
        print(f"\nTesting axis: {param_name} (Index {param_idx})")
        
        generated_images = []
        condition_vectors = []
        
        c_base_phys_copy = c_base_phys.copy()
        
        for val_phys in param_values_phys:
            # 3. 해당 축의 파라미터 값만 변경
            c_test_phys = c_base_phys_copy.copy()
            c_test_phys[param_idx] = val_phys
            
            # 4. 정규화
            c_test_norm = normalize_params(c_test_phys, stats)
            condition_vectors.append(c_test_norm)
            
            # 5. 이미지 생성
            desc = f"Generating {param_name}={val_phys:.2f}"
            img = generate_multiple_samples(model, diffusion, torch.from_numpy(c_test_norm).float(), 
                                           num_samples=1, cfg_scale=3.0, device=device, desc=desc)
            generated_images.append(img)
            
        # 6. 플롯 생성 (1xN 그리드)
        fig, axes = plt.subplots(1, n_steps, figsize=(n_steps * 3.5, 4.0))
        axes = axes.flatten()
        
        for i, img in enumerate(generated_images):
            title = f"{param_name} = {param_values_phys[i]:.2f}"
            plot_single_map(axes[i], img, title, extent)

        fig.suptitle(f"Manifold Sensitivity Test (Tangent Space)\nAxis: {param_name}", fontsize=14, y=1.08)
        
        plt.tight_layout()
        save_path = output_dir / f"manifold_sensitivity_{param_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
        plt.close()
        print(f"✓ Saved Sensitivity Plot: {save_path}")

    print("=" * 80)

# ============================================================================
# 실험 4: 매니폴드 경계 (OOD 탐지)
# Manifold_Analysis_Workflow.md - [실험 4: Boundary Test]
# ============================================================================

def run_ood_boundary_analysis(model, diffusion, c_base_norm, stats, output_dir, device):
    """
    물리적으로 불가능한 (Out-of-Distribution) 파라미터를 입력하여
    모델이 매니폴드의 '경계'를 학습했는지 테스트합니다.
    """
    print("\n" + "=" * 80)
    print("실험 4: 매니폴드 경계 (OOD) 분석")
    print("=" * 80)
    
    # 1. 기준(Base) 파라미터 (In-Distribution)
    c_base_phys = denormalize_params(c_base_norm, stats)
    print(f"Base (In-Distribution) params:\n  [Om={c_base_phys[0]:.3f}, s8={c_base_phys[1]:.3f}, ...]")
    
    # 2. 비물리적(OOD) 파라미터 정의
    # (Omega_m > 1, sigma_8이 극단적으로 높음)
    c_ood_1_phys = c_base_phys.copy()
    c_ood_1_phys[0] = 2.0  # Omega_m = 2.0 (비물리적)
    
    c_ood_2_phys = c_base_phys.copy()
    c_ood_2_phys[1] = 5.0  # sigma_8 = 5.0 (극단적)
    
    c_ood_3_phys = c_base_phys.copy()
    c_ood_3_phys[2] = 100.0 # A_SN1 = 100.0 (극단적)

    ood_conditions_phys = [c_ood_1_phys, c_ood_2_phys, c_ood_3_phys]
    ood_titles = [
        f"OOD 1: $\\Omega_m$ = {c_ood_1_phys[0]:.1f}",
        f"OOD 2: $\\sigma_8$ = {c_ood_2_phys[1]:.1f}",
        f"OOD 3: $A_{{SN1}}$ = {c_ood_3_phys[2]:.1f}"
    ]

    # 3. 정규화
    c_base_norm_tensor = torch.from_numpy(c_base_norm).float()
    ood_conditions_norm = [torch.from_numpy(normalize_params(c, stats)).float() for c in ood_conditions_phys]
    
    # 4. 이미지 생성
    img_base = generate_multiple_samples(model, diffusion, c_base_norm_tensor, 
                                        num_samples=1, cfg_scale=3.0, device=device, desc="Generating Base (In-Distribution)")
    
    generated_images_ood = []
    for i, cond_norm in enumerate(ood_conditions_norm):
        img = generate_multiple_samples(model, diffusion, cond_norm, 
                                        num_samples=1, cfg_scale=3.0, device=device, desc=f"Generating {ood_titles[i]}")
        generated_images_ood.append(img)
        
    # 5. 플롯 생성 (1x4 그리드)
    n_plots = len(generated_images_ood) + 1
    fig, axes = plt.subplots(1, n_plots, figsize=(n_plots * 3.5, 4.0))
    axes = axes.flatten()
    extent = [0, BOX_SIZE, 0, BOX_SIZE]

    # Base (In-Distribution) 맵
    plot_single_map(axes[0], img_base, f"Base (In-Distribution)\n[Om={c_base_phys[0]:.2f}, s8={c_base_phys[1]:.2f}]", extent)

    # OOD 맵들
    for i, img in enumerate(generated_images_ood):
        plot_single_map(axes[i+1], img, ood_titles[i], extent, cmap='inferno')

    fig.suptitle("Manifold Boundary Test (Out-of-Distribution)", fontsize=14, y=1.08)
    
    plt.tight_layout()
    save_path = output_dir / "manifold_ood_boundary.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', transparent=True)
    plt.close()
    
    print(f"\n✓ Saved OOD Boundary Plot: {save_path}")
    print("=" * 80)


# ============================================================================
# 메인 실행 함수
# ============================================================================

def main_manifold_analysis():
    """매니폴드 분석 실험 2, 3, 4를 실행하는 메인 함수"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 경로 설정 (연구자님의 환경에 맞게 수정)
    checkpoint_path = Path("/home/work/Cosmology/COSMO/outputs_backup/checkpoint_best.pt")
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    output_dir = Path("/home/work/Cosmology/COSMO/plots/08_manifold_analysis")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # --- 1. 데이터 로드 (한 번만) ---
    print("Loading data...")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    stats_path = data_dir / "normalization_stats.npy"
    
    stats = np.load(stats_path, allow_pickle=True).item()
    
    # create_dataloaders는 훈련/검증을 나누므로, 전체 파라미터를 직접 로드합니다.
    # (또는 val_loader를 크게 만들어도 됩니다)
    # 여기서는 val_loader를 사용한 기존 방식을 따르되, batch_size를 크게 하여
    # 검증셋의 상당 부분을 한 번에 가져옵니다.
    try:
        _, val_loader = create_dataloaders(
            maps_path=str(maps_path),
            params_path=str(params_path),
            batch_size=1500, # 검증셋 전체 (10000 * 0.1 = 1000)
            train_split=0.9,
            num_workers=0
        )
        _, all_val_params_normalized = next(iter(val_loader))
        all_val_params_normalized = all_val_params_normalized.numpy()
        print(f"Loaded {len(all_val_params_normalized)} validation parameters.")
    except FileNotFoundError:
        print(f"Error: Data files not found in {data_dir}")
        print("Please check data paths.")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Using dummy parameters for testing.")
        all_val_params_normalized = np.random.rand(100, 6) # Dummy data

    # --- 2. 모델 로드 (한 번만) ---
    try:
        model = load_model(checkpoint_path, device)
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        print("Please check model path.")
        return
        
    # --- 3. 디퓨전 셋업 (한 번만) ---
    diffusion = GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    # --- 4. 분석 실행 ---
    
    # 실험 2: 보간 (Interpolation)
    run_interpolation_analysis(
        model, diffusion, all_val_params_normalized, stats, 
        output_dir, device, n_steps=10
    )
    
    # 실험 3: 민감도 (Sensitivity)
    run_sensitivity_analysis(
        model, diffusion, all_val_params_normalized, stats, 
        output_dir, device, n_steps=5
    )
    
    # 실험 4: 경계 (OOD)
    # 민감도 분석에서 찾은 Lambda-CDM과 유사한 파라미터를 Base로 사용
    lambda_cdm = np.array([0.315, 0.811, 0.0, 0.0, 0.0, 0.0])
    all_params_phys = denormalize_params(all_val_params_normalized, stats)
    weights = np.array([1.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    distances = np.sqrt(np.sum(weights * (all_params_phys - lambda_cdm)**2, axis=1))
    base_idx = np.argmin(distances)
    c_base_norm = all_val_params_normalized[base_idx]
    
    run_ood_boundary_analysis(
        model, diffusion, c_base_norm, stats, 
        output_dir, device
    )

    print("\n" + "=" * 80)
    print("✅ 매니폴드 분석 전체 완료!")
    print("=" * 80)
    print(f"출력 디렉토리: {output_dir}")
    print(f"- manifold_interpolation.png")
    print(f"- manifold_sensitivity_Omega_m.png")
    print(f"- manifold_sensitivity_sigma_8.png")
    print(f"- manifold_sensitivity_A_SN1.png")
    print(f"- manifold_ood_boundary.png")
    print("=" * 80)


if __name__ == "__main__":
    main_manifold_analysis()