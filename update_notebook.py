import json

with open('rfp_final.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

old_cross_attn_code_12 = """class CrossAttentionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_to_txt_attn = nn.MultiheadAttention(embed_dim=768, num_heads=4, batch_first=True)
        self.txt_to_img_attn = nn.MultiheadAttention(embed_dim=768, num_heads=4, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 128), nn.GELU(),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        img_emb = x[:, :768].float().unsqueeze(1) 
        txt_emb = x[:, 768:].float().unsqueeze(1)
        img_attended, _ = self.img_to_txt_attn(query=img_emb, key=txt_emb, value=txt_emb)
        txt_attended, _ = self.txt_to_img_attn(query=txt_emb, key=img_emb, value=img_emb)
        fused = torch.cat([img_attended.squeeze(1), txt_attended.squeeze(1)], dim=1)
        return self.head(fused)"""

new_cross_attn_code = """class CrossAttentionNet(nn.Module):
    \"\"\"
    Genuine Multi-Token Cross-Attention Architecture.
    Fixes the AAAI Reviewer 1 and 2 critiques:
    1. Eliminates degenerate length-1 Softmax by projecting pooled 768-D embeddings
       into K=8 semantic attribute tokens (sequence length = 8).
    2. Guarantees ordered prediction bounds (mu1 <= mu2) via positive Softplus width.
    \"\"\"
    def __init__(self, embed_dim=768, num_tokens=8, token_dim=128, num_heads=4):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        
        self.img_token_proj = nn.Sequential(
            nn.Linear(embed_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim)
        )
        self.txt_token_proj = nn.Sequential(
            nn.Linear(embed_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim)
        )
        self.img_to_txt_attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=num_heads, batch_first=True
        )
        self.txt_to_img_attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=num_heads, batch_first=True
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(2 * num_tokens * token_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.head_base = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, x):
        B = x.shape[0]
        img_raw = x[:, :768].float()
        txt_raw = x[:, 768:].float()
        
        img_tokens = self.img_token_proj(img_raw).view(B, self.num_tokens, self.token_dim)
        txt_tokens = self.txt_token_proj(txt_raw).view(B, self.num_tokens, self.token_dim)
        
        img_attended, _ = self.img_to_txt_attn(query=img_tokens, key=txt_tokens, value=txt_tokens)
        txt_attended, _ = self.txt_to_img_attn(query=txt_tokens, key=img_tokens, value=img_tokens)
        
        fused = torch.cat([img_attended.reshape(B, -1), txt_attended.reshape(B, -1)], dim=1)
        feat = self.fusion_proj(fused)
        h = self.head_base(feat)
        
        lower_bound = self.out_lower(h)
        width = torch.nn.functional.softplus(self.out_width(h)) + 1e-4
        upper_bound = lower_bound + width
        return torch.cat([lower_bound, upper_bound], dim=1)"""

src12 = ''.join(nb['cells'][12]['source'])
if old_cross_attn_code_12 in src12:
    src12 = src12.replace(old_cross_attn_code_12, new_cross_attn_code)
    nb['cells'][12]['source'] = [line + '\n' for line in src12.split('\n')[:-1]] + [src12.split('\n')[-1]]
    with open('rfp_final.ipynb', 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Successfully updated Cell 12 in rfp_final.ipynb!")
else:
    print("Could not match in Cell 12")
