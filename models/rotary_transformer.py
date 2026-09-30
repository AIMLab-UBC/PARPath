import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def apply_rotary_pos_emb(x, cos_pos, sin_pos):
    """
    x: (N, seq_len, heads, head_dim)
    cos_pos: (N, seq_len, head_dim)
    sin_pos: (N, seq_len, head_dim)
    """
    N, seq_len, heads, head_dim = x.shape
    cos_pos = cos_pos.unsqueeze(2).expand(N, seq_len, heads, head_dim)
    sin_pos = sin_pos.unsqueeze(2).expand(N, seq_len, heads, head_dim)
    
    x_real, x_imag = x.view(N, seq_len, heads, head_dim // 2, 2).unbind(dim=-1)
    x_rotated = torch.stack((-x_imag, x_real), dim=-1).flatten(-2) # (N, seq_len, heads, head_dim)

    # apply the rotary positional embedding to the input x
    x = x * cos_pos + x_rotated * sin_pos
    return x


class RotaryPositionalEncoding2D(nn.Module):
    def __init__(self, dim):
        super(RotaryPositionalEncoding2D, self).__init__()
        dim = dim // 2 # split the dimension into 2 for height and width
        self.dim = dim
        self.inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))

    def forward(self, pos_emb):
        """
        pos_emb: (batch_size, seq_len, 2); one for height and one for width
        """
        # pos_emb: (batch_size, seq_len, 2)
        self.inv_freq = self.inv_freq.to(pos_emb.device)
        
        # calculate cos and sin values for height and width to generate (batch_size, seq_len, 2, dim // 2)
        sin = torch.sin(pos_emb[:, :, :, None] * self.inv_freq[None]).repeat_interleave(2, dim=-1)
        cos = torch.cos(pos_emb[:, :, :, None] * self.inv_freq[None]).repeat_interleave(2, dim=-1)

        sin = sin.flatten(2) # (batch_size, seq_len, dim)
        cos = cos.flatten(2) # (batch_size, seq_len, dim)
        
        # return cos and sin values for height and width
        return cos, sin


class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, embed_size, heads):
        super(MultiHeadAttentionWithRoPE, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        assert self.head_dim * heads == embed_size, "Embed size must be divisible by heads"
        
        self.value_fc = nn.Linear(embed_size, embed_size, bias=False)
        self.key_fc = nn.Linear(embed_size, embed_size, bias=False)
        self.query_fc = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)
    
        nn.init.xavier_uniform_(self.query_fc.weight)
        nn.init.xavier_uniform_(self.key_fc.weight)
        nn.init.xavier_uniform_(self.value_fc.weight)
        nn.init.xavier_uniform_(self.fc_out.weight)

    def create_attention_mask(self, sequence_mask):
        # sequence_mask shape: (batch, sequence)
        # Ensure at least one element is False in each row
        if torch.all(sequence_mask, dim=1).any():
            raise ValueError("Each row in the sequence mask must have at least one False element.")
        
        # Invert the mask (logical not) to mark positions where attention is allowed
        bool_mask = sequence_mask.logical_not()
        return bool_mask.unsqueeze(1)  # (N, 1, seq_len)


    def forward(self, x, pos_transform, mask):
        # pos_transform: tuple of (batch_size, seq_len, embed_size // heads) for cos and sin
        # mask: (N, seq_len)

        N, seq_len, _ = x.shape

        # Project input to queries, keys, and values
        queries = self.query_fc(x).reshape(N, seq_len, self.heads, self.head_dim)
        keys = self.key_fc(x).reshape(N, seq_len, self.heads, self.head_dim)
        values = self.value_fc(x).reshape(N, seq_len, self.heads, self.head_dim)
        
        # Apply Rotary Positional Embeddings in-place to avoid extra tensor creation
        keys = apply_rotary_pos_emb(keys, pos_transform[0], pos_transform[1])
        queries = apply_rotary_pos_emb(queries, pos_transform[0], pos_transform[1])
        
        # Permute for attention (no need to create new tensors unnecessarily)
        queries = queries.permute(0, 2, 1, 3)  # (batch, heads, seq_len, head_dim)
        keys = keys.permute(0, 2, 1, 3)        # (batch, heads, seq_len, head_dim)
        values = values.permute(0, 2, 1, 3)    # (batch, heads, seq_len, head_dim)

        # Create attention mask without expanding unnecessarily
        attn_mask = self.create_attention_mask(mask).unsqueeze(1)  # (N, 1, seq_len, seq_len)

        # Memory-efficient attention computation using built-in PyTorch function
        # scaled_dot_product_attention automatically broadcasts the mask over the heads
        out = torch.nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=attn_mask
        )

        # Final projection (avoid intermediate reshaping)
        out = out.permute(0, 2, 1, 3).reshape(N, seq_len, self.embed_size)  # (N, seq_len, embed_size)
        out = self.fc_out(out)  # (N, heads, seq_len, head_dim)

        return out


class RoPETransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout,):
        super(RoPETransformerBlock, self).__init__()
        self.attention = MultiHeadAttentionWithRoPE(embed_size, heads)
        
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, embed_size),
            nn.ReLU(),
            nn.Linear(embed_size, embed_size)
        )
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, pos_transform, mask):
        x = self.dropout1(self.attention(self.norm1(x), pos_transform, mask)) + x
        x = self.dropout2(self.feed_forward(self.norm2(x))) + x
        return x


class RoPETransformer(nn.Module):
    def __init__(self, num_layers, embed_size, heads, dropout):
        super(RoPETransformer, self).__init__()
        self.layers = nn.ModuleList(
            [RoPETransformerBlock(embed_size, heads, dropout) for _ in range(num_layers)]
        )
        self.rotary_emb = RotaryPositionalEncoding2D(embed_size // heads)

    def forward(self, x, position_width, position_height, mask, has_cls_token):
        """
        x: (N, seq_len, embed_size)
        position_width: (N, seq_len)
        position_height: (N, seq_len)
        mask: (N, seq_len)
        """
        N, seq_len, _ = x.shape
        
        pos = torch.stack([position_width, position_height], dim=-1) # position: (batch_size, seq_len, 2)
        pos_transform = self.rotary_emb(pos) # tuple of (batch_size, seq_len, embed_size // heads) for cos and sin

        if has_cls_token:
            cos_transform, sin_transform = pos_transform
            cos_transform = torch.cat((torch.ones(N, 1, cos_transform.shape[-1], device=cos_transform.device, dtype=cos_transform.dtype), cos_transform), dim=1)
            sin_transform = torch.cat((torch.zeros(N, 1, sin_transform.shape[-1], device=sin_transform.device, dtype=sin_transform.dtype), sin_transform), dim=1)            
            pos_transform = (cos_transform, sin_transform)
        
        for layer in self.layers:
            x = layer(x, pos_transform, mask)
        return x
