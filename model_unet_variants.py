"""
다양한 UNet 변형 모델들
기존 model_simple.py는 건드리지 않고 새로운 변형들을 실험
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


# ============================================================================
# 조건 주입 방식들
# ============================================================================

class AdditiveConditioning(nn.Module):
    """방식 1: 단순 덧셈 (현재 방식)"""
    def __init__(self, cond_dim, out_channels):
        super().__init__()
        self.mlp = nn.Linear(cond_dim, out_channels)
    
    def forward(self, x, cond):
        # cond: (B, cond_dim) -> (B, out_channels, 1, 1)
        c_emb = self.mlp(cond)[:, :, None, None]
        return x + c_emb


class ConcatenateConditioning(nn.Module):
    """방식 2: Concatenation"""
    def __init__(self, cond_dim, out_channels, spatial_size):
        super().__init__()
        self.spatial_size = spatial_size
        self.mlp = nn.Linear(cond_dim, out_channels)
    
    def forward(self, x, cond):
        # cond를 spatial dimensions로 확장
        B, C, H, W = x.shape
        c_emb = self.mlp(cond)[:, :, None, None]
        c_emb = c_emb.expand(B, -1, H, W)
        return torch.cat([x, c_emb], dim=1)  # 채널 방향으로 concat


class FiLMConditioning(nn.Module):
    """방식 3: FiLM (Feature-wise Linear Modulation)"""
    def __init__(self, cond_dim, out_channels):
        super().__init__()
        self.mlp = nn.Linear(cond_dim, out_channels * 2)  # scale과 shift
    
    def forward(self, x, cond):
        # FiLM: x * scale + shift
        params = self.mlp(cond)
        scale, shift = params.chunk(2, dim=1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]
        return x * (1 + scale) + shift


class CrossAttentionConditioning(nn.Module):
    """방식 4: Cross-Attention (더 강력하지만 느림)"""
    def __init__(self, channels, cond_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(cond_dim, channels)
        self.to_v = nn.Linear(cond_dim, channels)
        self.to_out = nn.Linear(channels, channels)
    
    def forward(self, x, cond):
        B, C, H, W = x.shape
        
        # Reshape for attention
        x_flat = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # Q from features, K,V from condition
        q = self.to_q(x_flat)
        k = self.to_k(cond).unsqueeze(1)  # (B, 1, C)
        v = self.to_v(cond).unsqueeze(1)
        
        # Multi-head attention
        q = q.reshape(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, H*W, C)
        out = self.to_out(out)
        
        # Residual
        out = x_flat + out
        out = out.transpose(1, 2).reshape(B, C, H, W)
        
        return out


# ============================================================================
# ResidualBlock with 조건 주입 옵션
# ============================================================================

class ResidualBlock(nn.Module):
    """조건 주입 방식을 선택할 수 있는 Residual Block"""
    def __init__(self, in_channels, out_channels, time_dim, cond_dim, 
                 conditioning_mode='additive', use_attention=False):
        super().__init__()
        
        self.use_attention = use_attention
        self.conditioning_mode = conditioning_mode
        
        # Time embedding
        self.time_mlp = nn.Linear(time_dim, out_channels)
        
        # Condition embedding - 방식에 따라 다름
        if conditioning_mode == 'additive':
            self.cond_layer = AdditiveConditioning(cond_dim, out_channels)
            conv1_in = in_channels
        elif conditioning_mode == 'concat':
            self.cond_layer = None  # concat은 block1 전에 처리
            conv1_in = in_channels + cond_dim  # MLP 거친 cond를 concat
            self.cond_mlp = nn.Linear(cond_dim, cond_dim)
        elif conditioning_mode == 'film':
            self.cond_layer = FiLMConditioning(cond_dim, out_channels)
            conv1_in = in_channels
        elif conditioning_mode == 'cross_attn':
            self.cond_layer = CrossAttentionConditioning(out_channels, cond_dim)
            conv1_in = in_channels
        
        # Convolution blocks
        self.block1 = nn.Sequential(
            nn.Conv2d(conv1_in, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),  # GroupNorm 사용
            nn.SiLU()  # SiLU (Swish) 사용
        )
        
        self.block2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )
        
        # Shortcut
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
        
        # Optional self-attention
        if use_attention:
            self.attn = nn.MultiheadAttention(out_channels, num_heads=4, batch_first=True)
            self.attn_norm = nn.GroupNorm(8, out_channels)
    
    def forward(self, x, t, c):
        # Time embedding
        t_emb = self.time_mlp(t)[:, :, None, None]
        
        # Condition 처리 - 방식에 따라 다름
        if self.conditioning_mode == 'concat':
            # Concat 방식
            c_emb = self.cond_mlp(c)[:, :, None, None]
            c_emb = c_emb.expand(-1, -1, x.shape[2], x.shape[3])
            x_cond = torch.cat([x, c_emb], dim=1)
            h = self.block1(x_cond)
        else:
            h = self.block1(x)
        
        # Time 추가
        h = h + t_emb
        
        # Condition 추가 (additive, film, cross_attn)
        if self.conditioning_mode != 'concat':
            h = self.cond_layer(h, c)
        
        h = self.block2(h)
        
        # Attention (optional)
        if self.use_attention:
            B, C, H, W = h.shape
            h_flat = h.flatten(2).transpose(1, 2)  # (B, H*W, C)
            h_attn, _ = self.attn(h_flat, h_flat, h_flat)
            h = h + h_attn.transpose(1, 2).reshape(B, C, H, W)
            h = self.attn_norm(h)
        
        return h + self.shortcut(x)


class DownBlock(nn.Module):
    """Downsampling block"""
    def __init__(self, in_channels, out_channels, time_dim, cond_dim, 
                 conditioning_mode='additive', use_attention=False):
        super().__init__()
        self.res = ResidualBlock(in_channels, out_channels, time_dim, cond_dim, 
                                conditioning_mode, use_attention)
        self.down = nn.Conv2d(out_channels, out_channels, 4, stride=2, padding=1)
    
    def forward(self, x, t, c):
        x = self.res(x, t, c)
        return self.down(x), x


class UpBlock(nn.Module):
    """Upsampling block"""
    def __init__(self, in_channels, skip_channels, out_channels, time_dim, cond_dim,
                 conditioning_mode='additive', use_attention=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1)
        self.res = ResidualBlock(in_channels + skip_channels, out_channels, time_dim, 
                                cond_dim, conditioning_mode, use_attention)
    
    def forward(self, x, skip, t, c):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.res(x, t, c)


# ============================================================================
# 다양한 UNet 변형들
# ============================================================================

class CompactUNet(nn.Module):
    """
    작은 UNet - 빠른 실험용
    - 적은 파라미터
    - 얕은 네트워크
    """
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=64,
        channel_mults=(1, 2, 4),  # 3단계만
        time_dim=128,
        conditioning_mode='additive',  # 'additive', 'concat', 'film', 'cross_attn'
    ):
        super().__init__()
        
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Condition embedding
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, cond_dim),
        )
        
        # Initial projection
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        # Downsampling
        self.downs = nn.ModuleList()
        channels = [base_channels]
        in_ch = base_channels
        
        for mult in channel_mults:
            out_ch = base_channels * mult
            self.downs.append(DownBlock(in_ch, out_ch, time_dim, cond_dim, conditioning_mode))
            channels.append(out_ch)
            in_ch = out_ch
        
        # Middle
        self.mid = ResidualBlock(in_ch, in_ch, time_dim, cond_dim, conditioning_mode)
        
        # Upsampling
        self.ups = nn.ModuleList()
        
        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            skip_ch = channels.pop()
            self.ups.append(UpBlock(in_ch, skip_ch, out_ch, time_dim, cond_dim, conditioning_mode))
            in_ch = out_ch
        
        # Final projection
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, 1)
        )
    
    def forward(self, x, t, cond):
        # Embeddings
        t_emb = self.time_mlp(t)
        c_emb = self.cond_mlp(cond)
        
        # Initial
        x = self.init_conv(x)
        
        # Downsampling
        skips = []
        for down in self.downs:
            x, skip = down(x, t_emb, c_emb)
            skips.append(skip)
        
        # Middle
        x = self.mid(x, t_emb, c_emb)
        
        # Upsampling
        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip, t_emb, c_emb)
        
        # Final
        return self.final_conv(x)


class AttentionUNet(nn.Module):
    """
    Attention 추가된 UNet
    - Self-attention 사용
    - 더 강력하지만 느림
    """
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        cond_dim=6,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        time_dim=256,
        conditioning_mode='film',  # FiLM이 attention과 잘 맞음
        attention_levels=(False, False, True, True),  # 깊은 층에만 attention
    ):
        super().__init__()
        
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Condition embedding
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, cond_dim),
        )
        
        # Initial projection
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        # Downsampling
        self.downs = nn.ModuleList()
        channels = [base_channels]
        in_ch = base_channels
        
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            use_attn = attention_levels[i] if i < len(attention_levels) else False
            self.downs.append(DownBlock(in_ch, out_ch, time_dim, cond_dim, 
                                       conditioning_mode, use_attn))
            channels.append(out_ch)
            in_ch = out_ch
        
        # Middle (with attention)
        self.mid = ResidualBlock(in_ch, in_ch, time_dim, cond_dim, 
                                conditioning_mode, use_attention=True)
        
        # Upsampling
        self.ups = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_mults)):
            out_ch = base_channels * mult
            skip_ch = channels.pop()
            use_attn = attention_levels[len(channel_mults)-1-i] if i < len(attention_levels) else False
            self.ups.append(UpBlock(in_ch, skip_ch, out_ch, time_dim, cond_dim, 
                                   conditioning_mode, use_attn))
            in_ch = out_ch
        
        # Final projection
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, 1)
        )
    
    def forward(self, x, t, cond):
        # Embeddings
        t_emb = self.time_mlp(t)
        c_emb = self.cond_mlp(cond)
        
        # Initial
        x = self.init_conv(x)
        
        # Downsampling
        skips = []
        for down in self.downs:
            x, skip = down(x, t_emb, c_emb)
            skips.append(skip)
        
        # Middle
        x = self.mid(x, t_emb, c_emb)
        
        # Upsampling
        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip, t_emb, c_emb)
        
        # Final
        return self.final_conv(x)


if __name__ == "__main__":
    print("=" * 80)
    print("UNet Variants Test")
    print("=" * 80)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256)
    t = torch.randint(0, 1000, (batch_size,))
    cond = torch.randn(batch_size, 6)
    
    # Test 1: CompactUNet with different conditioning modes
    print("\n1. CompactUNet - 다양한 조건 주입 방식")
    print("-" * 80)
    
    for mode in ['additive', 'concat', 'film', 'cross_attn']:
        print(f"\n  Conditioning: {mode}")
        model = CompactUNet(conditioning_mode=mode)
        params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {params:,}")
        
        out = model(x, t, cond)
        print(f"  Output shape: {out.shape}")
        assert x.shape == out.shape
        print(f"  ✓ Test passed!")
    
    # Test 2: AttentionUNet
    print("\n2. AttentionUNet")
    print("-" * 80)
    model_attn = AttentionUNet(base_channels=64, channel_mults=(1, 2, 4))
    params_attn = sum(p.numel() for p in model_attn.parameters())
    print(f"Parameters: {params_attn:,}")
    
    out_attn = model_attn(x, t, cond)
    print(f"Output shape: {out_attn.shape}")
    assert x.shape == out_attn.shape
    print("✓ Test passed!")
    
    print("\n" + "=" * 80)
    print("✓ All tests passed!")
    print("=" * 80)

