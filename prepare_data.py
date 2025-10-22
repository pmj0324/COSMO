"""
데이터 전처리: params를 15번 반복하여 maps와 매칭
"""
import numpy as np
import os

# 경로 설정
DATA_DIR = "/Users/pmj0324/Sicence/cosmo/Data"
OUTPUT_DIR = "/Users/pmj0324/Sicence/cosmo/New/processed_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("데이터 로딩 중...")
print("=" * 80)

# 원본 데이터 로드
params = np.loadtxt(os.path.join(DATA_DIR, "2D", "params_LH_IllustrisTNG.txt"))
maps = np.load(os.path.join(DATA_DIR, "2D", "Maps_Mcdm_IllustrisTNG_LH_z=0.00.npy"))

print(f"원본 params shape: {params.shape}")  # (1000, 6)
print(f"원본 maps shape: {maps.shape}")      # (15000, 256, 256)

# params를 15번씩 반복
params_expanded = np.repeat(params, 15, axis=0)
print(f"\n확장된 params shape: {params_expanded.shape}")  # (15000, 6)

# 매칭 확인
assert params_expanded.shape[0] == maps.shape[0], "샘플 수가 일치하지 않습니다!"
print(f"✓ 데이터 매칭 완료: {params_expanded.shape[0]} 샘플")

print("\n" + "=" * 80)
print("데이터 정규화 중...")
print("=" * 80)

# Maps 로그 스케일 정규화 (큰 값 범위 처리)
print(f"Maps 원본 - Min: {maps.min():.2e}, Max: {maps.max():.2e}")
maps_log = np.log10(maps + 1e-10)  # log scale
print(f"Maps log - Min: {maps_log.min():.4f}, Max: {maps_log.max():.4f}")

# [-1, 1] 범위로 정규화
maps_min, maps_max = maps_log.min(), maps_log.max()
maps_normalized = 2 * (maps_log - maps_min) / (maps_max - maps_min) - 1
print(f"Maps 정규화 - Min: {maps_normalized.min():.4f}, Max: {maps_normalized.max():.4f}")

# Params 정규화 ([0, 1] 범위)
params_min = params_expanded.min(axis=0)
params_max = params_expanded.max(axis=0)
params_normalized = (params_expanded - params_min) / (params_max - params_min)
print(f"\nParams 정규화 완료")
print(f"각 파라미터 범위: {params_normalized.min(axis=0)} ~ {params_normalized.max(axis=0)}")

print("\n" + "=" * 80)
print("데이터 저장 중...")
print("=" * 80)

# 저장
np.save(os.path.join(OUTPUT_DIR, "maps_normalized.npy"), maps_normalized.astype(np.float32))
np.save(os.path.join(OUTPUT_DIR, "params_normalized.npy"), params_normalized.astype(np.float32))

# 정규화 통계 저장 (역정규화용)
normalization_stats = {
    'maps_min': maps_min,
    'maps_max': maps_max,
    'params_min': params_min,
    'params_max': params_max
}
np.save(os.path.join(OUTPUT_DIR, "normalization_stats.npy"), normalization_stats)

print(f"✓ 저장 완료:")
print(f"  - maps_normalized.npy: {maps_normalized.shape}")
print(f"  - params_normalized.npy: {params_normalized.shape}")
print(f"  - normalization_stats.npy")
print(f"\n저장 경로: {OUTPUT_DIR}")

