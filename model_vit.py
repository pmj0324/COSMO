"""
Vision Transformer (ViT) 기반 조건부 디퓨전 모델
"""
import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Time step embedding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class PatchEmbedding(nn.Module):
    """이미지를 패치로 나누고 임베딩"""
    def __init__(self, img_size=256, patch_size=16, in_channels=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Conv2d를 사용한 패치 임베딩 (더 효율적)
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)  # (B, embed_dim, N_patches)
        x = x.transpose(1, 2)  # (B, N_patches, embed_dim)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head Self-Attention"""
    def __init__(self, embed_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # QKV 계산
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Combine heads
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x


class MLP(nn.Module):
    """Feed-forward network"""
    def __init__(self, in_features, hidden_features=None, out_features=None, dropout=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer Encoder Block with Time and Condition modulation"""
    def __init__(self, embed_dim, num_heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout=dropout)
        
        # Time and Condition modulation (AdaLN - Adaptive Layer Normalization)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim * 2)
        )
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim * 2)
        )
    
    def forward(self, x, time_emb, cond_emb):
        # Time and condition modulation
        time_scale, time_shift = self.time_mlp(time_emb).chunk(2, dim=1)
        cond_scale, cond_shift = self.cond_mlp(cond_emb).chunk(2, dim=1)
        
        # Combine time and condition
        scale = time_scale + cond_scale
        shift = time_shift + cond_shift
        
        # Self-Attention with residual
        x = x + self.attn(self.modulate(self.norm1(x), scale, shift))
        
        # MLP with residual
        x = x + self.mlp(self.modulate(self.norm2(x), scale, shift))
        
        return x
    
    def modulate(self, x, scale, shift):
        # AdaLN modulation
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTViT(nn.Module):
    """
    Diffusion Vision Transformer (DiT-ViT)
    Vision Transformer 기반 조건부 디퓨전 모델
    """
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_patches = (img_size // patch_size) ** 2
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        
        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        # Condition embedding
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Unpatchify - 패치를 다시 이미지로
        self.unpatchify = nn.Sequential(
            nn.Linear(embed_dim, patch_size * patch_size * out_channels),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, t, cond):
        """
        Args:
            x: (B, C, H, W) noisy image
            t: (B,) timestep
            cond: (B, cond_dim) conditions
        Returns:
            (B, C, H, W) predicted noise
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, N_patches, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Time and condition embeddings
        time_emb = self.time_embed(t)  # (B, embed_dim)
        cond_emb = self.cond_embed(cond)  # (B, embed_dim)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, time_emb, cond_emb)
        
        # Final norm
        x = self.norm(x)
        
        # Unpatchify
        x = self.unpatchify(x)  # (B, N_patches, patch_size^2 * out_channels)
        
        # Reshape to image
        x = self.rearrange_patches_to_image(x, B)
        
        return x
    
    def rearrange_patches_to_image(self, x, batch_size):
        """패치를 이미지로 재구성"""
        # x: (B, N_patches, patch_size^2 * out_channels)
        patch_size = self.patch_size
        h = w = self.img_size // patch_size
        
        x = x.reshape(batch_size, h, w, patch_size, patch_size, -1)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C, h, patch_size, w, patch_size)
        x = x.reshape(batch_size, -1, self.img_size, self.img_size)
        
        return x


class DiTViTSmall(nn.Module):
    """작은 ViT 모델 (빠른 실험용)"""
    def __init__(self, img_size=256, patch_size=16, in_channels=1, out_channels=1, cond_dim=6):
        super().__init__()
        self.model = DiTViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            cond_dim=cond_dim,
            embed_dim=256,
            depth=4,
            num_heads=4,
            mlp_ratio=3.0,
            dropout=0.1,
        )
    
    def forward(self, x, t, cond):
        return self.model(x, t, cond)


class DiTViTBase(nn.Module):
    """기본 ViT 모델"""
    def __init__(self, img_size=256, patch_size=16, in_channels=1, out_channels=1, cond_dim=6):
        super().__init__()
        self.model = DiTViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            cond_dim=cond_dim,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            dropout=0.1,
        )
    
    def forward(self, x, t, cond):
        return self.model(x, t, cond)


class DiTViTLarge(nn.Module):
    """큰 ViT 모델 (고성능)"""
    def __init__(self, img_size=256, patch_size=16, in_channels=1, out_channels=1, cond_dim=6):
        super().__init__()
        self.model = DiTViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            cond_dim=cond_dim,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4.0,
            dropout=0.1,
        )
    
    def forward(self, x, t, cond):
        return self.model(x, t, cond)


if __name__ == "__main__":
    print("=" * 80)
    print("Vision Transformer Models Test")
    print("=" * 80)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256)
    t = torch.randint(0, 1000, (batch_size,))
    cond = torch.randn(batch_size, 6)
    
    # Test Small model
    print("\n1. DiTViT-Small")
    print("-" * 80)
    model_small = DiTViTSmall()
    params_small = sum(p.numel() for p in model_small.parameters())
    print(f"Parameters: {params_small:,}")
    
    out_small = model_small(x, t, cond)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out_small.shape}")
    assert x.shape == out_small.shape, "Shape mismatch!"
    print("✓ Test passed!")
    
    # Test Base model
    print("\n2. DiTViT-Base")
    print("-" * 80)
    model_base = DiTViTBase()
    params_base = sum(p.numel() for p in model_base.parameters())
    print(f"Parameters: {params_base:,}")
    
    out_base = model_base(x, t, cond)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out_base.shape}")
    assert x.shape == out_base.shape, "Shape mismatch!"
    print("✓ Test passed!")
    
    # Test Large model
    print("\n3. DiTViT-Large")
    print("-" * 80)
    model_large = DiTViTLarge()
    params_large = sum(p.numel() for p in model_large.parameters())
    print(f"Parameters: {params_large:,}")
    
    out_large = model_large(x, t, cond)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out_large.shape}")
    assert x.shape == out_large.shape, "Shape mismatch!"
    print("✓ Test passed!")
    
    # Comparison
    print("\n" + "=" * 80)
    print("Model Comparison")
    print("=" * 80)
    print(f"DiTViT-Small:  {params_small:,} parameters")
    print(f"DiTViT-Base:   {params_base:,} parameters")
    print(f"DiTViT-Large:  {params_large:,} parameters")
    print("\n✓ All tests passed!")

