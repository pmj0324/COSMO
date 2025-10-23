"""
저장된 NPZ 파일 로드하고 사용하는 예제
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_and_inspect_npz(npz_path):
    """NPZ 파일 로드하고 내용 확인"""
    print(f"\n{'='*80}")
    print(f"Loading: {npz_path.name}")
    print(f"{'='*80}")
    
    # 데이터 로드
    data = np.load(npz_path)
    
    # 저장된 키들 확인
    print("\n📋 저장된 데이터:")
    for key in data.files:
        print(f"  - {key}: {data[key].shape if hasattr(data[key], 'shape') else type(data[key])}")
    
    # 조건 파라미터 출력
    print("\n🌌 Cosmological Parameters:")
    param_names = data['param_names']
    condition = data['condition']
    for name, value in zip(param_names, condition):
        print(f"  {name}: {value:.6f}")
    
    # CFG scales
    print(f"\n🎯 CFG Scales: {data['cfg_scales']}")
    
    # 이미지 통계 - 정규화 버전
    print("\n📊 Real Image Statistics (Normalized):")
    real_normalized = data['real_image_normalized']
    print(f"  Shape: {real_normalized.shape}")
    print(f"  Mean: {real_normalized.mean():.6f}")
    print(f"  Std: {real_normalized.std():.6f}")
    print(f"  Min: {real_normalized.min():.6f}")
    print(f"  Max: {real_normalized.max():.6f}")
    
    # 이미지 통계 - 원본 스케일
    print("\n📊 Real Image Statistics (Original Scale):")
    real_original = data['real_image_original']
    print(f"  Shape: {real_original.shape}")
    print(f"  Mean: {real_original.mean():.4e}")
    print(f"  Std: {real_original.std():.4e}")
    print(f"  Min: {real_original.min():.4e}")
    print(f"  Max: {real_original.max():.4e}")
    
    print("\n✅ 생성된 이미지들 (Normalized):")
    cfg_scales = data['cfg_scales']
    for cfg in cfg_scales:
        key = f'generated_cfg_{cfg}_normalized'
        if key in data.files:
            gen_img = data[key]
            print(f"  CFG={cfg}: Mean={gen_img.mean():.6f}, Std={gen_img.std():.6f}")
    
    print("\n✅ 생성된 이미지들 (Original Scale):")
    for cfg in cfg_scales:
        key = f'generated_cfg_{cfg}_original'
        if key in data.files:
            gen_img = data[key]
            print(f"  CFG={cfg}: Mean={gen_img.mean():.4e}, Std={gen_img.std():.4e}")
    
    return data


def plot_from_npz(npz_path, save_path=None, use_original_scale=True):
    """NPZ 파일에서 데이터 읽어서 플롯
    
    Args:
        npz_path: NPZ 파일 경로
        save_path: 저장 경로 (None이면 화면에 표시)
        use_original_scale: True면 원본 스케일, False면 정규화된 버전
    """
    data = np.load(npz_path)
    
    # 스케일 선택
    if use_original_scale:
        real_image = data['real_image_original']
        scale_suffix = '_original'
        scale_name = 'Original Scale'
    else:
        real_image = data['real_image_normalized']
        scale_suffix = '_normalized'
        scale_name = 'Normalized'
    
    cfg_scales = data['cfg_scales']
    condition = data['condition']
    param_names = data['param_names']
    
    n_cols = len(cfg_scales) + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 4, 4.5))
    
    # Real image
    im0 = axes[0].imshow(real_image, cmap='viridis')
    axes[0].set_title('Real Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    
    # Generated images
    for i, cfg in enumerate(cfg_scales, 1):
        key = f'generated_cfg_{cfg}{scale_suffix}'
        gen_img = data[key]
        im = axes[i].imshow(gen_img, cmap='viridis')
        axes[i].set_title(f'CFG={cfg}', fontsize=14, fontweight='bold')
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    
    # Title with condition info
    param_str = ', '.join([f'{name.decode() if isinstance(name, bytes) else name}={val:.3f}' 
                          for name, val in zip(param_names, condition)])
    fig.suptitle(f'Loaded from NPZ ({scale_name})\nCondition: [{param_str}]', fontsize=12, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved plot: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_cfg_effects(npz_path, use_original_scale=False):
    """CFG scale 효과 정량적 비교
    
    Args:
        npz_path: NPZ 파일 경로
        use_original_scale: True면 원본 스케일, False면 정규화된 버전
    """
    data = np.load(npz_path)
    
    # 스케일 선택
    if use_original_scale:
        real_image = data['real_image_original']
        scale_suffix = '_original'
        scale_name = 'Original Scale'
    else:
        real_image = data['real_image_normalized']
        scale_suffix = '_normalized'
        scale_name = 'Normalized'
    
    cfg_scales = data['cfg_scales']
    
    print(f"\n{'='*80}")
    print(f"CFG Scale 효과 분석 ({scale_name})")
    print(f"{'='*80}")
    
    print(f"\n{'CFG':<8} {'MSE':<12} {'MAE':<12} {'Corr':<12} {'Mean Diff':<12} {'Std Ratio':<12}")
    print("-" * 80)
    
    for cfg in cfg_scales:
        key = f'generated_cfg_{cfg}{scale_suffix}'
        gen_img = data[key]
        
        # 통계
        mse = np.mean((gen_img - real_image) ** 2)
        mae = np.mean(np.abs(gen_img - real_image))
        corr = np.corrcoef(real_image.flatten(), gen_img.flatten())[0, 1]
        mean_diff = np.abs(gen_img.mean() - real_image.mean())
        std_ratio = gen_img.std() / real_image.std()
        
        print(f"{cfg:<8.1f} {mse:<12.6f} {mae:<12.6f} {corr:<12.6f} {mean_diff:<12.6f} {std_ratio:<12.6f}")


def main():
    """메인 함수"""
    # NPZ 파일들이 있는 디렉토리
    npz_dir = Path("/home/work/Cosmology/COSMO/plots/04_cfg_comparison")
    
    # 모든 npz 파일 찾기
    npz_files = sorted(npz_dir.glob("sample_*.npz"))
    
    if not npz_files:
        print(f"❌ No NPZ files found in {npz_dir}")
        return
    
    print(f"✓ Found {len(npz_files)} NPZ files")
    
    # 각 파일 확인
    for npz_file in npz_files:
        # 데이터 확인
        data = load_and_inspect_npz(npz_file)
        
        # CFG 효과 분석 - 정규화된 버전
        compare_cfg_effects(npz_file, use_original_scale=False)
        
        # CFG 효과 분석 - 원본 스케일
        compare_cfg_effects(npz_file, use_original_scale=True)
        
        # 플롯 다시 그리기 - 정규화된 버전
        output_path_norm = npz_dir / f"replot_{npz_file.stem}_normalized.png"
        plot_from_npz(npz_file, output_path_norm, use_original_scale=False)
        
        # 플롯 다시 그리기 - 원본 스케일
        output_path_orig = npz_dir / f"replot_{npz_file.stem}_original.png"
        plot_from_npz(npz_file, output_path_orig, use_original_scale=True)
    
    print(f"\n{'='*80}")
    print("✅ 완료!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

