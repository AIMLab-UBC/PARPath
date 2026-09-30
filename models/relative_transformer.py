import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnableRelativePositionEncoding(nn.Module):

    """
    Example usage:
    rep = relative_transformer.LearnableRelativePositionEncoding(d_model=2, max_len=3, absolute_distance=True)
    rep(torch.tensor([0, 1, 2], dtype=torch.long))
    """
    def __init__(self, d_model, max_len, absolute_distance):
        super(LearnableRelativePositionEncoding, self).__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.absolute_distance = absolute_distance
        
        # Create learnable relative position encodings
        self.relative_position_embeddings = nn.Embedding(2 * max_len - 1 if not self.absolute_distance else max_len, d_model)
        nn.init.xavier_uniform_(self.relative_position_embeddings.weight)

    def forward(self, position_ids):
        """Get the relative position encodings for the input sequence length."""
        relative_pos = position_ids.unsqueeze(-1) - position_ids.unsqueeze(-2)
        relative_pos = relative_pos + self.max_len - 1 if not self.absolute_distance else torch.abs(relative_pos)
        return self.relative_position_embeddings(relative_pos)



class RelativeSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len, dropout=0.1):
        super(RelativeSelfAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        
        if max_len is not None:
            self.x_relative_position_encoding_k = LearnableRelativePositionEncoding(self.head_dim, max_len=max_len, absolute_distance=True)
            # self.y_relative_position_encoding_k = LearnableRelativePositionEncoding(self.head_dim, max_len=max_len, absolute_distance=True)
            # self.x_relative_position_encoding_v = LearnableRelativePositionEncoding(d_model, max_len=max_len, absolute_distance=True)
            # self.y_relative_position_encoding_v = LearnableRelativePositionEncoding(d_model, max_len=max_len, absolute_distance=True)
        else:
            self.x_relative_position_encoding_k = None
            # self.y_relative_position_encoding_k = None
            # self.x_relative_position_encoding_v = None
            # self.y_relative_position_encoding_v = None

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, d_model)
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.xavier_uniform_(self.key.weight)
        nn.init.xavier_uniform_(self.value.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

        nn.init.constant_(self.query.bias, 0.)
        nn.init.constant_(self.key.bias, 0.)
        nn.init.constant_(self.value.bias, 0.)
        nn.init.constant_(self.out_proj.bias, 0.)

    def forward(self, x, mask, x_position, y_position, has_cls_token):
        batch_size, seq_len, _ = x.size()
        
        q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2) # (batch_size, num_heads, seq_len, head_dim)
        k = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2) # (batch_size, num_heads, seq_len, head_dim)
        v = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2) # (batch_size, num_heads, seq_len, head_dim)
        
        # scores = torch.matmul(q, k.transpose(-2, -1)) # (batch_size, num_heads, seq_len, seq_len)
        scores = torch.einsum('bnsd,bnpd->bnsp', q, k)
        
        if self.x_relative_position_encoding_k is not None:
            x_relative_position_k = self.x_relative_position_encoding_k(x_position) # (batch_size, seq_len, seq_len, head_dim)
            y_relative_position_k = self.x_relative_position_encoding_k(y_position) # (batch_size, seq_len, seq_len, head_dim)
            relative_positions_k = (x_relative_position_k + y_relative_position_k) / 2 # (batch_size, seq_len, seq_len, head_dim)
            if has_cls_token:
                # add zeros for the first index in dims 1 and 2
                relative_positions_k = torch.cat([torch.zeros_like(relative_positions_k[:, :, :1, :]), relative_positions_k], dim=2)
                relative_positions_k = torch.cat([torch.zeros_like(relative_positions_k[:, :1, :, :]), relative_positions_k], dim=1)
            # pos_score = torch.matmul(q.unsqueeze(-2), relative_positions_k.unsqueeze(1).repeat(1, self.num_heads, 1, 1, 1).transpose(-1, -2)).squeeze(-2)
            pos_score = torch.einsum('bnsd,bsqd->bnsq', q, relative_positions_k)
            scores = scores + pos_score

        scores = scores / (self.head_dim ** 0.5)

        if mask is not None:
            mask_2d = (1 - mask.float()).unsqueeze(-1) @ (1 - mask.float()).unsqueeze(-2)
            mask_2d = 1 - mask_2d
            mask_2d = mask_2d.bool()
            mask_2d = mask_2d.unsqueeze(1).expand_as(scores)
            scores = scores.masked_fill(mask_2d, 1e-9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.out_proj(attn_output)
        
        return output

class TransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, max_len, dropout=0.1):
        super(TransformerLayer, self).__init__()
        self.self_attn = RelativeSelfAttention(d_model, num_heads, max_len, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, mask, x_position, y_position, has_cls_token):
        x2 = self.self_attn(x, mask, x_position, y_position, has_cls_token)
        x = x + self.dropout1(x2)
        x = self.norm1(x)
        
        x2 = self.linear2(self.dropout(F.relu(self.linear1(x))))
        x = x + self.dropout2(x2)
        x = self.norm2(x)
        
        return x

class Transformer(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dim_feedforward, max_len, dropout=0.1):
        super(Transformer, self).__init__()
        self.layers = nn.ModuleList([TransformerLayer(d_model, num_heads, dim_feedforward, max_len=max_len, dropout=dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x, mask, x_position, y_position, has_cls_token):
        for layer in self.layers:
            x = layer(x, mask, x_position, y_position, has_cls_token)
        x = self.norm(x)
        return x
