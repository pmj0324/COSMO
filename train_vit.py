"""
Vision Transformer 기반 조건부 디퓨전 모델 학습
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

from model_vit import DiTViTSmall, DiTViTBase, DiTViTLarge
from diffusion import GaussianDiffusion
from dataset import create_dataloaders


class EarlyStopping:
    """Early stopping handler"""
    def __init__(self, patience=10, min_delta=1e-4, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        score = -val_loss if self.mode == 'min' else val_loss
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


class DiffusionTrainer:
    """
    디퓨전 모델 학습 클래스
    """
    def __init__(
        self,
        model,
        diffusion,
        train_loader,
        val_loader,
        device='cuda',
        lr=1e-4,
        weight_decay=1e-4,
        cfg_prob=0.1,  # CFG를 위한 unconditional 확률
        output_dir='./outputs_vit',
    ):
        self.model = model.to(device)
        self.diffusion = diffusion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.cfg_prob = cfg_prob
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler (ReduceLROnPlateau)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-7
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(patience=15, min_delta=1e-4)
        
        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': []
        }
        
    def train_epoch(self, epoch):
        """한 에폭 학습"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, (images, params) in enumerate(pbar):
            images = images.to(self.device)
            params = params.to(self.device)
            
            # Random timesteps
            t = torch.randint(
                0, self.diffusion.timesteps, (images.shape[0],), device=self.device
            ).long()
            
            # Classifier-Free Guidance: randomly drop conditions
            if self.cfg_prob > 0:
                mask = torch.rand(params.shape[0], device=self.device) < self.cfg_prob
                params_masked = params.clone()
                params_masked[mask] = 0  # Zero out conditions
            else:
                params_masked = params
            
            # Compute loss
            loss = self.diffusion.p_losses(self.model, images, t, params_masked)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self):
        """검증"""
        self.model.eval()
        total_loss = 0
        
        for images, params in tqdm(self.val_loader, desc='Validation'):
            images = images.to(self.device)
            params = params.to(self.device)
            
            # Random timesteps
            t = torch.randint(
                0, self.diffusion.timesteps, (images.shape[0],), device=self.device
            ).long()
            
            # Compute loss (no CFG masking for validation)
            loss = self.diffusion.p_losses(self.model, images, t, params)
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    @torch.no_grad()
    def check_gaussian_convergence(self):
        """가우시안 수렴 확인"""
        print("\n" + "=" * 80)
        print("Forward Diffusion → Gaussian 수렴 체크")
        print("=" * 80)
        
        # 샘플 하나 가져오기
        images, params = next(iter(self.val_loader))
        images = images[:1].to(self.device)  # 첫 번째 샘플만
        params = params[:1].to(self.device)
        
        stats = self.diffusion.check_gaussian_distribution(
            self.model, images, params, num_steps=10
        )
        
        print("\nTimestep | Mean    | Std")
        print("-" * 30)
        for t, mean, std in stats:
            print(f"{t:8d} | {mean:7.4f} | {std:7.4f}")
        
        final_mean, final_std = stats[-1][1], stats[-1][2]
        print(f"\n최종 분포: N({final_mean:.4f}, {final_std:.4f}²)")
        print(f"✓ 표준 가우시안 N(0, 1)에 수렴하는지 확인: ", end='')
        
        if abs(final_mean) < 0.1 and abs(final_std - 1.0) < 0.2:
            print("✓ 성공!")
        else:
            print("⚠ 편차 있음 (정상 범위일 수 있음)")
        
        return stats
    
    @torch.no_grad()
    def sample_and_save(self, epoch, num_samples=4, cfg_scale=2.0):
        """샘플링 및 저장"""
        self.model.eval()
        
        # 검증 데이터에서 조건 가져오기
        _, params = next(iter(self.val_loader))
        params = params[:num_samples].to(self.device)
        
        # DDIM 샘플링
        samples = self.diffusion.ddim_sample(
            self.model,
            shape=(num_samples, 1, 256, 256),
            cond=params,
            ddim_timesteps=50,
            cfg_scale=cfg_scale,
            progress=False
        )
        
        # 시각화
        fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 4, 4))
        
        for i in range(num_samples):
            sample = samples[i, 0].cpu().numpy()
            axes[i].imshow(sample, cmap='viridis')
            axes[i].axis('off')
            axes[i].set_title(f'Sample {i+1}')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'samples_epoch_{epoch:04d}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_history(self):
        """학습 히스토리 플롯"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training History')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Learning rate
        axes[1].plot(self.history['lr'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_history.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """체크포인트 저장"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
        }
        
        # 최신 체크포인트 저장
        torch.save(checkpoint, self.output_dir / 'checkpoint_last.pt')
        
        # 최고 성능 체크포인트 저장
        if is_best:
            torch.save(checkpoint, self.output_dir / 'checkpoint_best.pt')
            print(f"✓ Best model saved! (Val Loss: {val_loss:.4f})")
    
    def train(self, num_epochs=100, sample_every=10, check_gaussian_every=50):
        """전체 학습 루프"""
        print("=" * 80)
        print("학습 시작 - Vision Transformer (ViT)")
        print("=" * 80)
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print(f"Epochs: {num_epochs}")
        print(f"CFG probability: {self.cfg_prob}")
        print("=" * 80)
        
        # 초기 가우시안 체크
        self.check_gaussian_convergence()
        
        best_val_loss = float('inf')
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate()
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['lr'].append(current_lr)
            
            # Scheduler step
            self.scheduler.step(val_loss)
            
            # Log
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  LR:         {current_lr:.2e}")
            
            # Save checkpoint
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
            self.save_checkpoint(epoch, val_loss, is_best)
            
            # Sample
            if epoch % sample_every == 0:
                print(f"  Generating samples...")
                self.sample_and_save(epoch)
            
            # Gaussian check
            if epoch % check_gaussian_every == 0:
                self.check_gaussian_convergence()
            
            # Plot history
            self.plot_history()
            
            # Early stopping
            if self.early_stopping(val_loss):
                print(f"\n⚠ Early stopping triggered at epoch {epoch}")
                break
        
        print("\n" + "=" * 80)
        print("학습 완료!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"출력 디렉토리: {self.output_dir}")
        print("=" * 80)


def main():
    """메인 함수"""
    # 설정
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 경로
    data_dir = Path("/home/work/Cosmology/COSMO/processed_data")
    maps_path = data_dir / "maps_normalized.npy"
    params_path = data_dir / "params_normalized.npy"
    
    # 출력 디렉토리 - 겹치면 자동으로 새 이름 생성
    base_output_dir = Path("/home/work/Cosmology/COSMO/outputs_vit")
    if base_output_dir.exists() and any(base_output_dir.iterdir()):
        # 폴더가 존재하고 비어있지 않으면 timestamp 추가
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"/home/work/Cosmology/COSMO/outputs_vit_{timestamp}")
        print(f"\n⚠️  'outputs_vit' 폴더가 이미 존재하고 파일이 있습니다.")
        print(f"   새 폴더로 저장: outputs_vit_{timestamp}\n")
    else:
        output_dir = base_output_dir
    
    # 하이퍼파라미터
    config = {
        'batch_size': 16,  # ViT는 메모리를 더 많이 사용하므로 작게 시작
        'num_epochs': 200,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'model_size': 'base',  # 'small', 'base', 'large'
        'timesteps': 1000,
        'cfg_prob': 0.1,  # 10% unconditional training
        'train_split': 0.9,
    }
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # 데이터로더 생성
    train_loader, val_loader = create_dataloaders(
        maps_path=str(maps_path),
        params_path=str(params_path),
        batch_size=config['batch_size'],
        train_split=config['train_split'],
        num_workers=4
    )
    
    # 모델 생성 - 크기 선택
    if config['model_size'] == 'small':
        model = DiTViTSmall()
        print("✓ Using DiTViT-Small")
    elif config['model_size'] == 'base':
        model = DiTViTBase()
        print("✓ Using DiTViT-Base")
    elif config['model_size'] == 'large':
        model = DiTViTLarge()
        print("✓ Using DiTViT-Large")
    else:
        raise ValueError(f"Unknown model size: {config['model_size']}")
    
    # 디퓨전 프로세스
    diffusion = GaussianDiffusion(
        timesteps=config['timesteps'],
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    
    # 트레이너
    trainer = DiffusionTrainer(
        model=model,
        diffusion=diffusion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        cfg_prob=config['cfg_prob'],
        output_dir=output_dir,
    )
    
    # 학습 시작
    trainer.train(
        num_epochs=config['num_epochs'],
        sample_every=1,
        check_gaussian_every=20
    )


if __name__ == "__main__":
    main()

