import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchTokenCrossAttentionNet(nn.Module):
    """
    Gold-Standard Token- and Patch-Level Multimodal Cross-Attention Architecture (Option 2).
    
    Directly answers AAAI Reviewer 79Ks and Reviewer fbXx:
    - Visual input: N_v spatial patch tokens (e.g., 49 or 196 image patches) from CLIP ViT-L/14.
    - Textual input: N_t word tokens (e.g., 32 or 77 tokens) from CLIP ViT-L/14 text encoder.
    - Computes true bidirectional cross-modal attention matrices:
        A_img->txt (N_v x N_t) : each visual patch attends across all words.
        A_txt->img (N_t x N_v) : each word attends across all visual regions.
    - Strictly enforces mu1 <= mu2 via positive Softplus width.
    """
    def __init__(self, embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Layer Norms prior to attention
        self.ln_v = nn.LayerNorm(embed_dim)
        self.ln_t = nn.LayerNorm(embed_dim)
        
        # Bidirectional Multihead Attention
        # Image patches query Text words
        self.img_to_txt_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        # Text words query Image patches
        self.txt_to_img_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        
        # Post-attention projection & pooling
        self.v_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.t_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # Fusion Head (Combines pooled attended visual + textual representations)
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU()
        )
        
        # Strictly Ordered Output Bounds (mu1 <= mu2)
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, v_tokens, t_tokens, t_mask=None, return_heatmaps=False):
        """
        v_tokens: [B, N_v, D]  (Image spatial patches)
        t_tokens: [B, N_t, D]  (Text word tokens)
        t_mask:   [B, N_t]     (Optional boolean padding mask for text)
        """
        B = v_tokens.shape[0]
        
        # Normalize tokens
        v_norm = self.ln_v(v_tokens.float())
        t_norm = self.ln_t(t_tokens.float())
        
        # 1. Image patches attend to Text words
        # key_padding_mask: True indicates position should be ignored
        v_att, attn_weights_v2t = self.img_to_txt_attn(
            query=v_norm, key=t_norm, value=t_norm,
            key_padding_mask=(~t_mask) if t_mask is not None else None
        )
        # Residual connection
        v_fused = self.v_proj(v_norm + v_att)  # [B, N_v, hidden_dim]
        
        # 2. Text words attend to Image patches
        t_att, attn_weights_t2v = self.txt_to_img_attn(
            query=t_norm, key=v_norm, value=v_norm
        )
        # Residual connection
        t_fused = self.t_proj(t_norm + t_att)  # [B, N_t, hidden_dim]
        
        # 3. Global Pooling over spatial & sequence dimensions
        # Mean pool across visual patches: [B, hidden_dim]
        v_pool = v_fused.mean(dim=1)
        
        # Masked mean pool across text tokens: [B, hidden_dim]
        if t_mask is not None:
            mask_expanded = t_mask.unsqueeze(-1).float()
            t_pool = (t_fused * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
        else:
            t_pool = t_fused.mean(dim=1)
            
        # 4. Joint Multimodal Fusion
        fused = torch.cat([v_pool, t_pool], dim=1)  # [B, 2 * hidden_dim]
        h = self.fusion(fused)
        
        # 5. Guaranteed Ordered Price Interval (mu1 <= mu2)
        lower_bound = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        upper_bound = lower_bound + width
        
        out = torch.cat([lower_bound, upper_bound], dim=1)
        
        if return_heatmaps:
            return out, attn_weights_v2t, attn_weights_t2v
        return out
