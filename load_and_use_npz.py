"""
NPZ 파일 로드 및 활용 예제
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_generated_samples(npz_path):
    """
    생성된 NPZ 파일 로드
    
    Returns:
        samples: (N, 256, 256) generated dark matter maps
        params: (N, 6) cosmological parameters
        metadata: dict with generation info
    """
    data = np.load(npz_path)
    
    samples = data['samples']
    params = data['params']
    
    # 메타데이터 추출
    metadata = {}
    for key in data.keys():
        if key not in ['samples', 'params']:
            metadata[key] = data[key]
    
    print(f"✓ Loaded from {npz_path}")
    print(f"  Samples: {samples.shape}")
    print(f"  Params: {params.shape}")
    print(f"  Metadata: {metadata}")
    
    return samples, params, metadata


def visualize_loaded_samples(samples, params, num_display=6):
    """로드된 샘플 시각화"""
    num_display = min(num_display, len(samples))
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    for i in range(num_display):
        ax = axes[i]
        im = ax.imshow(samples[i], cmap='viridis')
        ax.axis('off')
        
        # 파라미터 정보 표시
        param_str = ', '.join([f'{p:.2f}' for p in params[i][:3]])
        ax.set_title(f'Sample {i+1}\n[{param_str}...]', fontsize=10)
        
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    return fig


def compare_multiple_npz(npz_paths, sample_idx=0):
    """
    여러 NPZ 파일의 같은 인덱스 샘플 비교
    (다른 CFG scale로 생성된 샘플 비교)
    """
    fig, axes = plt.subplots(1, len(npz_paths), figsize=(len(npz_paths) * 4, 4))
    if len(npz_paths) == 1:
        axes = [axes]
    
    for i, npz_path in enumerate(npz_paths):
        data = np.load(npz_path)
        sample = data['samples'][sample_idx]
        cfg_scale = data['cfg_scale']
        
        ax = axes[i]
        im = ax.imshow(sample, cmap='viridis')
        ax.axis('off')
        ax.set_title(f'CFG scale = {cfg_scale}', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.suptitle(f'Sample {sample_idx+1} with Different CFG Scales', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def get_sample_statistics(samples):
    """샘플 통계 계산"""
    stats = {
        'mean': samples.mean(),
        'std': samples.std(),
        'min': samples.min(),
        'max': samples.max(),
        'median': np.median(samples),
        'per_sample_mean': samples.mean(axis=(1, 2)),
        'per_sample_std': samples.std(axis=(1, 2)),
    }
    return stats


def main():
    """메인 함수 - 사용 예제"""
    npz_dir = Path("/home/work/Cosmology/COSMO/generated_npz")
    output_dir = Path("/home/work/Cosmology/COSMO/npz_usage_examples")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("=" * 80)
    print("NPZ 파일 사용 예제")
    print("=" * 80)
    
    # 1. 단일 NPZ 파일 로드
    print("\n1. NPZ 파일 로드")
    print("-" * 80)
    npz_path = npz_dir / "generated_cfg2.0_n16.npz"
    samples, params, metadata = load_generated_samples(npz_path)
    
    # 2. 통계 계산
    print("\n2. 샘플 통계")
    print("-" * 80)
    stats = get_sample_statistics(samples)
    print(f"  Overall mean: {stats['mean']:.4f}")
    print(f"  Overall std:  {stats['std']:.4f}")
    print(f"  Min value:    {stats['min']:.4f}")
    print(f"  Max value:    {stats['max']:.4f}")
    print(f"  Median:       {stats['median']:.4f}")
    
    # 3. 시각화
    print("\n3. 샘플 시각화")
    print("-" * 80)
    fig = visualize_loaded_samples(samples, params, num_display=6)
    fig.savefig(output_dir / "loaded_samples_visualization.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved to {output_dir / 'loaded_samples_visualization.png'}")
    
    # 4. 다른 CFG scale 비교
    print("\n4. 다양한 CFG scale 비교")
    print("-" * 80)
    npz_files = [
        npz_dir / "generated_cfg1.5_n16.npz",
        npz_dir / "generated_cfg2.0_n16.npz",
        npz_dir / "generated_cfg3.0_n16.npz",
    ]
    
    for sample_idx in [0, 5, 10]:
        fig = compare_multiple_npz(npz_files, sample_idx=sample_idx)
        fig.savefig(output_dir / f"cfg_comparison_sample_{sample_idx}.png", 
                   dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"✓ Saved comparison for sample {sample_idx}")
    
    # 5. 특정 샘플 추출 및 저장
    print("\n5. 특정 샘플 추출")
    print("-" * 80)
    selected_samples = samples[0:3]  # 처음 3개 샘플
    selected_params = params[0:3]
    
    # 새로운 NPZ로 저장
    subset_path = output_dir / "selected_samples.npz"
    np.savez_compressed(
        subset_path,
        samples=selected_samples,
        params=selected_params,
        note="Selected subset of samples for specific analysis"
    )
    print(f"✓ Saved subset to {subset_path}")
    print(f"  Shape: {selected_samples.shape}")
    
    # 6. 파라미터별 그룹화
    print("\n6. 파라미터 분석")
    print("-" * 80)
    
    # Omega_m 기준으로 정렬
    omega_m = params[:, 0]
    sorted_indices = np.argsort(omega_m)
    
    print(f"  Omega_m range: [{omega_m.min():.3f}, {omega_m.max():.3f}]")
    print(f"  Lowest Omega_m indices: {sorted_indices[:3]}")
    print(f"  Highest Omega_m indices: {sorted_indices[-3:]}")
    
    # 파라미터 분포 시각화
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    param_names = ['Ωₘ', 'σ₈', 'Aₛₙ₁', 'Aₐ𝒈ₙ₁', 'Aₛₙ₂', 'Aₐ𝒈ₙ₂']
    
    for i, ax in enumerate(axes.flatten()):
        ax.hist(params[:, i], bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel(param_names[i], fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'{param_names[i]} Distribution', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "parameter_distributions.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved parameter distributions")
    
    # 7. 재현성 확인
    print("\n7. 실제 데이터 파라미터로 생성된 샘플 확인")
    print("-" * 80)
    real_params_npz = npz_dir / "generated_from_real_params.npz"
    if real_params_npz.exists():
        real_samples, real_params, real_metadata = load_generated_samples(real_params_npz)
        print(f"  Real indices used: {real_metadata.get('real_indices', 'N/A')}")
    
    print("\n" + "=" * 80)
    print("✓ 모든 예제 완료!")
    print("=" * 80)
    print(f"\n📁 결과 저장 위치: {output_dir}")
    print("\n💡 사용 팁:")
    print("  1. NPZ 파일은 압축되어 있어 용량이 작습니다")
    print("  2. 메타데이터에 생성 조건이 모두 포함되어 있습니다")
    print("  3. 나중에 재현하거나 추가 분석할 때 유용합니다")
    print("  4. 여러 NPZ 파일을 로드해서 비교 분석 가능합니다")


if __name__ == "__main__":
    main()

