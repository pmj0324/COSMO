"""
조건부 디퓨전 모델을 위한 데이터셋
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class CosmologyDataset(Dataset):
    """
    Dark matter maps + cosmological parameters 데이터셋
    """
    def __init__(self, maps_path, params_path, transform=None):
        """
        Args:
            maps_path: 정규화된 maps .npy 파일 경로
            params_path: 정규화된 params .npy 파일 경로
            transform: 추가 변환 (optional)
        """
        self.maps = np.load(maps_path)  # (N, 256, 256)
        self.params = np.load(params_path)  # (N, 6)
        self.transform = transform
        
        assert len(self.maps) == len(self.params), "Maps와 params 개수가 일치하지 않습니다!"
        
    def __len__(self):
        return len(self.maps)
    
    def __getitem__(self, idx):
        # Map: (256, 256) -> (1, 256, 256) 채널 추가
        map_data = torch.FloatTensor(self.maps[idx]).unsqueeze(0)
        
        # Params: (6,)
        params = torch.FloatTensor(self.params[idx])
        
        if self.transform:
            map_data = self.transform(map_data)
            
        return map_data, params


def create_dataloaders(maps_path, params_path, batch_size=16, train_split=0.9, num_workers=4):
    """
    Train/Validation 데이터로더 생성
    
    Args:
        maps_path: maps 파일 경로
        params_path: params 파일 경로
        batch_size: 배치 크기
        train_split: 학습 데이터 비율
        num_workers: 데이터 로딩 워커 수
        
    Returns:
        train_loader, val_loader
    """
    # 전체 데이터셋 로드
    full_dataset = CosmologyDataset(maps_path, params_path)
    
    # Train/Val 분할
    total_size = len(full_dataset)
    train_size = int(total_size * train_split)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 재현성
    )
    
    # 데이터로더 생성
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"데이터셋 분할 완료:")
    print(f"  - Train: {train_size} 샘플")
    print(f"  - Val: {val_size} 샘플")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # 테스트
    maps_path = "/Users/pmj0324/Sicence/cosmo/New/processed_data/maps_normalized.npy"
    params_path = "/Users/pmj0324/Sicence/cosmo/New/processed_data/params_normalized.npy"
    
    train_loader, val_loader = create_dataloaders(
        maps_path, params_path, batch_size=8
    )
    
    # 샘플 확인
    for maps, params in train_loader:
        print(f"Maps shape: {maps.shape}")  # (batch, 1, 256, 256)
        print(f"Params shape: {params.shape}")  # (batch, 6)
        print(f"Maps range: [{maps.min():.4f}, {maps.max():.4f}]")
        break

