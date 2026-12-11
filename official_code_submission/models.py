import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTokenCrossAttentionNet(nn.Module):
    """
    Genuine Query-Dependent Cross-Modal Attention Architecture for RefurbTrust.
    
    Multi-token multimodal and baseline network architectures:
    1. Replaces the mathematically degenerate length-1 Softmax (which was always 1.0)
       by projecting 768-D pooled CLIP vectors into K=8 semantic attribute tokens.
    2. Attention map is an 8x8 matrix where image tokens attend dynamically to text tokens
       based on query-key interactions.
    3. Strictly enforces mu1 <= mu2 (lower bound <= upper bound) via a positive Softplus width.
    """
    def __init__(self, embed_dim=768, num_tokens=8, token_dim=128, num_heads=4):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        
        # Subspace Token Projections: [B, 768] -> [B, K, token_dim]
        self.img_token_proj = nn.Sequential(
            nn.Linear(embed_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim)
        )
        self.txt_token_proj = nn.Sequential(
            nn.Linear(embed_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim)
        )
        
        # Bidirectional Multi-Head Cross-Attention
        self.img_to_txt_attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=num_heads, batch_first=True
        )
        self.txt_to_img_attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=num_heads, batch_first=True
        )
        
        # Fusion projection
        self.fusion_proj = nn.Sequential(
            nn.Linear(2 * num_tokens * token_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        
        # Bound Prediction Head
        self.head_base = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)  # Lower bound mu1
        self.out_width = nn.Linear(128, 1)  # Strictly positive width via Softplus

    def forward(self, x, return_attn_weights=False):
        B = x.shape[0]
        img_raw = x[:, :768].float()
        txt_raw = x[:, 768:].float()
        
        # 1. Project to K=8 attribute tokens
        img_tokens = self.img_token_proj(img_raw).view(B, self.num_tokens, self.token_dim)
        txt_tokens = self.txt_token_proj(txt_raw).view(B, self.num_tokens, self.token_dim)
        
        # 2. Dynamic Cross-Attention: Softmax operates over K=8 tokens
        img_attended, weights_img_txt = self.img_to_txt_attn(
            query=img_tokens, key=txt_tokens, value=txt_tokens
        )
        txt_attended, weights_txt_img = self.txt_to_img_attn(
            query=txt_tokens, key=img_tokens, value=img_tokens
        )
        
        # 3. Concatenate attended features
        fused = torch.cat([
            img_attended.reshape(B, -1),
            txt_attended.reshape(B, -1)
        ], dim=1)
        
        feat = self.fusion_proj(fused)
        h = self.head_base(feat)
        
        # 4. Enforce guaranteed interval ordering: mu1 <= mu2
        lower_bound = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        upper_bound = lower_bound + width
        
        out = torch.cat([lower_bound, upper_bound], dim=1)
        if return_attn_weights:
            return out, weights_img_txt, weights_txt_img
        return out


class ConcatenationBaselineNet(nn.Module):
    """
    Standard Feature Concatenation Baseline (Pooled Feature Baseline).
    Directly passes the concatenated 1536-D [img; txt] vector through an MLP
    without cross-attention to isolate the true benefit of cross-modal attention.
    """
    def __init__(self, in_features=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, x):
        h = self.net(x.float())
        lower_bound = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        upper_bound = lower_bound + width
        return torch.cat([lower_bound, upper_bound], dim=1)


class PaperBaselineMLP(nn.Module):
    """
    Standard MLP Head used as ensemble members 1-4.
    """
    def __init__(self, in_features=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, x):
        h = self.net(x.float())
        lower_bound = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        upper_bound = lower_bound + width
        return torch.cat([lower_bound, upper_bound], dim=1)
