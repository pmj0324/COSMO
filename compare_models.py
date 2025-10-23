"""
UNet vs ViT 모델 비교 스크립트
"""
import torch
import time
from model_simple import SimpleUNet
from model_vit import DiTViTSmall, DiTViTBase, DiTViTLarge


def count_parameters(model):
    """모델의 파라미터 개수 계산"""
    return sum(p.numel() for p in model.parameters())


def measure_inference_time(model, x, t, cond, num_runs=100, warmup=10):
    """추론 시간 측정"""
    device = next(model.parameters()).device
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x, t, cond)
    
    # Measure
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(x, t, cond)
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    end = time.time()
    
    avg_time = (end - start) / num_runs * 1000  # ms
    return avg_time


def measure_memory(model, x, t, cond):
    """메모리 사용량 측정 (CUDA만)"""
    device = next(model.parameters()).device
    if device.type != 'cuda':
        return 0
    
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(x, t, cond)
    
    memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    return memory_mb


def main():
    print("=" * 100)
    print("UNet vs ViT 모델 비교")
    print("=" * 100)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    # 테스트 입력
    batch_size = 1
    x = torch.randn(batch_size, 1, 256, 256)
    t = torch.randint(0, 1000, (batch_size,))
    cond = torch.randn(batch_size, 6)
    
    # 모델 정의
    models = {
        'UNet-64': SimpleUNet(base_channels=64, channel_mults=(1, 2, 4, 8)),
        'UNet-128': SimpleUNet(base_channels=128, channel_mults=(1, 2, 4, 8)),
        'UNet-256': SimpleUNet(base_channels=256, channel_mults=(1, 2, 4, 8)),
        'DiTViT-Small': DiTViTSmall(),
        'DiTViT-Base': DiTViTBase(),
        'DiTViT-Large': DiTViTLarge(),
    }
    
    results = []
    
    for name, model in models.items():
        print(f"\n{'-' * 100}")
        print(f"Testing: {name}")
        print(f"{'-' * 100}")
        
        model = model.to(device)
        model.eval()
        
        # 파라미터 개수
        params = count_parameters(model)
        print(f"Parameters: {params:,}")
        
        # 추론 시간
        inference_time = measure_inference_time(model, x, t, cond, num_runs=50)
        print(f"Inference time: {inference_time:.2f} ms")
        
        # 메모리 사용량 (CUDA만)
        if device == 'cuda':
            memory = measure_memory(model, x, t, cond)
            print(f"Memory: {memory:.2f} MB")
        else:
            memory = 0
        
        # 출력 확인
        with torch.no_grad():
            output = model(x.to(device), t.to(device), cond.to(device))
            print(f"Output shape: {output.shape}")
        
        results.append({
            'name': name,
            'params': params,
            'time': inference_time,
            'memory': memory,
        })
        
        # 메모리 정리
        del model
        torch.cuda.empty_cache() if device == 'cuda' else None
    
    # 결과 요약
    print("\n" + "=" * 100)
    print("비교 결과 요약")
    print("=" * 100)
    print(f"\n{'Model':<20} {'Parameters':>15} {'Time (ms)':>12} {'Memory (MB)':>15} {'Relative Speed':>15}")
    print("-" * 100)
    
    baseline_time = results[0]['time']
    
    for r in results:
        params_str = f"{r['params']:,}"
        time_str = f"{r['time']:.2f}"
        memory_str = f"{r['memory']:.2f}" if r['memory'] > 0 else "N/A"
        relative_speed = f"{baseline_time / r['time']:.2f}x"
        
        print(f"{r['name']:<20} {params_str:>15} {time_str:>12} {memory_str:>15} {relative_speed:>15}")
    
    # 파라미터 효율성
    print("\n" + "=" * 100)
    print("파라미터 효율성 (Parameters per Unit Time)")
    print("=" * 100)
    print(f"\n{'Model':<20} {'Efficiency':>20}")
    print("-" * 100)
    
    for r in results:
        efficiency = r['params'] / r['time']
        print(f"{r['name']:<20} {efficiency:>20,.0f}")
    
    # 추천 사항
    print("\n" + "=" * 100)
    print("추천 사항")
    print("=" * 100)
    
    # 가장 빠른 모델
    fastest = min(results, key=lambda x: x['time'])
    print(f"\n🚀 가장 빠른 모델: {fastest['name']} ({fastest['time']:.2f} ms)")
    
    # 가장 작은 모델
    smallest = min(results, key=lambda x: x['params'])
    print(f"💾 가장 작은 모델: {smallest['name']} ({smallest['params']:,} params)")
    
    # 가장 효율적인 모델 (속도/크기 균형)
    if device == 'cuda':
        most_efficient = min(results, key=lambda x: x['time'] * x['memory'])
        print(f"⚡ 가장 효율적인 모델: {most_efficient['name']}")
    
    # 성능 vs 속도
    print("\n📊 사용 시나리오:")
    print("  - 빠른 프로토타이핑: UNet-64 또는 UNet-128")
    print("  - 균형잡힌 성능: UNet-128 또는 DiTViT-Small")
    print("  - 최고 성능: DiTViT-Base 또는 DiTViT-Large")
    print("  - 제한된 메모리: UNet-64")
    
    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()

