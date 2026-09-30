import torch
import time
import torch.nn

import models.utils
import models.relative_transformer
import models.rotary_transformer

import numpy as np
import dgl


class AverageCombinator(torch.nn.Module):

    def __init__(self):
        super(AverageCombinator, self).__init__()

    def forward(self, embeddings, study_indexes):
        final_batch_size = len(torch.unique(study_indexes))
        output = models.utils.aggregate_with_index(feature=embeddings, index=study_indexes,
                                                   batch_size=final_batch_size)
        return output


class MaxCombinator(torch.nn.Module):

    def __init__(self):
        super(MaxCombinator, self).__init__()

    def forward(self, embeddings, study_indexes):
        final_batch_size = len(torch.unique(study_indexes))
        study_indexes = study_indexes.type(torch.LongTensor).to(embeddings.device)

        # convert to batch-based
        fixed_embedding = torch.zeros((final_batch_size, embeddings.size(1))).to(embeddings.device)
        for id in range(final_batch_size):
            valid_index = study_indexes == id
            fixed_embedding[id] = torch.max(embeddings[valid_index], dim=0, keepdim=False)[0]

        return fixed_embedding


class Linear(AverageCombinator):

    def __init__(self, dim_features):
        super(Linear, self).__init__()
        self.linear = torch.nn.Linear(dim_features, dim_features)

    def forward(self, embeddings, study_indexes):
        embeddings = self.linear(embeddings)
        return super(Linear, self).forward(embeddings, study_indexes)


class AttentionCombinator(torch.nn.Module):

    def __init__(self, dim_features):
        super(AttentionCombinator, self).__init__()
        self._dim_features = dim_features
        self._backbone = torch.nn.Linear(self._dim_features, 1)

    @staticmethod
    def _softmax(attn, index, batch_size):
        dtype = attn.dtype
        attn = torch.exp(attn)
        # Note: skip this part and replace it with mean in the next step
        # attn_sum = torch.zeros_like(attn, dtype=attn.dtype).to(attn.device)
        # attn_sum.scatter_(dim=0, index=index[..., None], src=models.utils.sum_with_index(attn, index, batch_size))
        # attn = attn / attn_sum
        return attn.to(dtype=dtype), models.utils.sum_with_index(attn, index, batch_size).to(dtype=dtype)

    def forward(self, embedding, study_indexes, coord=None):
        study_indexes = study_indexes.type(torch.LongTensor).to(embedding.device)
        final_batch_size = len(torch.unique(study_indexes))
        
        for i in range(final_batch_size):
            valid_index = study_indexes == i
            assert valid_index.any(), 'There should be at least one valid index for each study.'
        
        attn = self._backbone(embedding)
        attn, attn_sum = self._softmax(attn, study_indexes, final_batch_size)
        embedding = embedding * attn
        embedding = models.utils.sum_with_index(embedding, study_indexes, final_batch_size) / attn_sum
        return embedding


class BottomUpAttentionCombinator(torch.nn.Module):

    def __init__(self, dim_features):
        super(BottomUpAttentionCombinator, self).__init__()
        self._attention_combinator = AttentionCombinator(dim_features)
        self._dim_features = dim_features
        self._attn_shared_backbone = torch.nn.Linear(self._dim_features, self._dim_features // 2, bias=False)
        self._attn_backbone_key = torch.nn.Sequential(self._attn_shared_backbone, torch.nn.Linear(self._dim_features // 2, self._dim_features))
        self._attn_backbone_value = torch.nn.Sequential(self._attn_shared_backbone, torch.nn.Linear(self._dim_features // 2, self._dim_features))
    
    def forward(self, embedding, study_indexes):
        final_batch_size = len(torch.unique(study_indexes))
        global_embedding = self._attention_combinator(embedding, study_indexes)

        index = study_indexes.unsqueeze(1).repeat(1, self._dim_features).to(global_embedding.device, dtype=torch.int64)
        patient_embedding = torch.gather(input=global_embedding, dim=0, index=index)

        patch_embedding = self._attn_backbone_key(embedding)
        attn = (patch_embedding * patient_embedding).sum(dim=1, keepdim=True)
        
        attn_sum = models.utils.sum_with_index(attn, study_indexes, final_batch_size).type(attn.dtype)
        embedding = self._attn_backbone_value(embedding) * attn
        embedding = models.utils.sum_with_index(embedding, study_indexes, final_batch_size) / attn_sum
        return embedding


class TransformerCombinator(torch.nn.Module):
    def __init__(self, dim_features, n_head, num_layers, pool='mean', positional_encoding_max_len=None, en_relative_augmentation=False):
        super(TransformerCombinator, self).__init__()
        self._pool = pool
        self._dim_features = dim_features
        self._en_relative_augmentation = en_relative_augmentation
        self._positional_encoding_max_len = positional_encoding_max_len
        self.projector = torch.nn.Linear(self._dim_features, self._dim_features)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=self._dim_features,
                                                         nhead=n_head,
                                                         dim_feedforward=self._dim_features)
        self._transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self._cls_token = torch.nn.Parameter(torch.randn(1, 1, self._dim_features)) if self._pool == 'token' else None
        self._x_position_emb, self._y_position_emb = None, None
        if positional_encoding_max_len is not None:
            self._x_position_emb = torch.nn.Parameter(torch.randn(positional_encoding_max_len, self._dim_features) / 2) 
            self._y_position_emb = torch.nn.Parameter(torch.randn(positional_encoding_max_len, self._dim_features) / 2)

    def _relative_coordinate_augmentation(self, coordinate):
        if not self._en_relative_augmentation:
            assert coordinate.min() >= 0 and coordinate.max() < self._positional_encoding_max_len, 'The coordinate should be within the positional encoding max length.'
            return coordinate
        backward_limit = -coordinate.min().item() # inclusive
        forward_limit = self._positional_encoding_max_len - coordinate.max().item() # exclusive
        if forward_limit <= backward_limit:
            raise ValueError('The positional encoding max length is too small for the given coordinate range. {} vs {}'.format(forward_limit, backward_limit))
        shift = np.random.randint(low=backward_limit, high=forward_limit)
        return coordinate + shift

    def forward(self, embedding, study_indexes, coord):
        device = embedding.device
        final_batch_size = torch.max(study_indexes).item() + 1
        study_indexes = study_indexes.type(torch.LongTensor).to(device)
        # assert all([s >= 0 or s < final_batch_size for s in study_indexes]), 'Study indexes should be within the range of final batch size.'

        check_time = time.time()

        # Convert to batch-based
        max_n_dim = torch.bincount(study_indexes).max().item()
        fixed_embedding = torch.zeros((final_batch_size, max_n_dim, self._dim_features), device=device)
        fixed_mask = torch.ones((final_batch_size, max_n_dim), dtype=torch.bool, device=device)

        # Project embedding
        embedding = self.projector(embedding)

        # Fill in the fixed embedding
        for id in range(final_batch_size):
            valid_index = study_indexes == id
            assert valid_index.any(), 'There should be at least one valid index for each study.'

            fixed_embedding[id, :valid_index.sum()] = embedding[valid_index]
            fixed_mask[id, :valid_index.sum()] = False  # False where there's actual data
            # add positional encoding
            if self._x_position_emb is not None and self._y_position_emb is not None:
                coord = coord.type(torch.LongTensor).to(device)
                x_coord = self._relative_coordinate_augmentation(coord[valid_index, 0])
                y_coord = self._relative_coordinate_augmentation(coord[valid_index, 1])
                x_embedding = self._x_position_emb[x_coord]
                y_embedding = self._y_position_emb[y_coord]
                fixed_embedding[id, :valid_index.sum()] += x_embedding + y_embedding

        # Add cls token if needed
        if self._cls_token is not None:
            cls_token = self._cls_token.repeat(final_batch_size, 1, 1)
            fixed_embedding = torch.cat((cls_token, fixed_embedding), dim=1)
            cls_mask = torch.zeros((final_batch_size, 1), dtype=torch.bool).to(device)  # False for cls token
            fixed_mask = torch.cat((cls_mask, fixed_mask), dim=1)

        # Pass through transformer
        fixed_embedding = fixed_embedding.permute(1, 0, 2)
        embedding = self._transformer(fixed_embedding, src_key_padding_mask=fixed_mask)
        embedding = embedding.permute(1, 0, 2)

        if self._pool == 'mean':
            embedding = (embedding * (~fixed_mask).unsqueeze(-1)).sum(dim=1) / (~fixed_mask).sum(dim=1, keepdim=True)
        elif self._pool == 'token':
            embedding = embedding[:, 0]
        
        return embedding


class RelativeTransformerCombinator(torch.nn.Module):
    def __init__(self, dim_features, n_head, num_layers, pool='mean', positional_encoding_max_len=None):
        super(RelativeTransformerCombinator, self).__init__()
        self._pool = pool
        self._dim_features = dim_features
        self.projector = torch.nn.Linear(self._dim_features, self._dim_features)
        self._transformer = models.relative_transformer.Transformer(num_layers, dim_features, n_head, dim_features, positional_encoding_max_len, dropout=0.1)
        self._cls_token = torch.nn.Parameter(torch.randn(1, 1, self._dim_features)) if self._pool == 'token' else None

    def forward(self, embedding, study_indexes, coord):
        device = embedding.device
        final_batch_size = len(torch.unique(study_indexes))
        study_indexes = study_indexes.type(torch.LongTensor).to(device)

        # Convert to batch-based
        max_n_dim = torch.max(torch.unique(study_indexes, return_counts=True)[1]).item()
        fixed_embedding = torch.zeros((final_batch_size, max_n_dim, self._dim_features)).to(device)
        fixed_mask = torch.ones((final_batch_size, max_n_dim), dtype=torch.bool).to(device)
        x_position_ids = torch.zeros((final_batch_size, max_n_dim), dtype=torch.int64).to(device)
        y_position_ids = torch.zeros((final_batch_size, max_n_dim), dtype=torch.int64).to(device)
        
        # Project embedding
        embedding = self.projector(embedding)

        # Fill in the fixed embedding
        for id in range(final_batch_size):
            valid_index = study_indexes == id
            assert valid_index.any(), 'There should be at least one valid index for each study.'
            fixed_embedding[id, :valid_index.sum()] = embedding[valid_index]
            fixed_mask[id, :valid_index.sum()] = False  # False where there's actual data
            x_position_ids[id, :valid_index.sum()] = coord[valid_index, 0]
            y_position_ids[id, :valid_index.sum()] = coord[valid_index, 1]


        # Add cls token if needed TODO: position encoding for cls token
        if self._cls_token is not None:
            cls_token = self._cls_token.repeat(final_batch_size, 1, 1)
            fixed_embedding = torch.cat((cls_token, fixed_embedding), dim=1)
            cls_mask = torch.zeros((final_batch_size, 1), dtype=torch.bool).to(device)  # False for cls token
            fixed_mask = torch.cat((cls_mask, fixed_mask), dim=1)

        # Pass through transformer
        coord = coord.type(torch.IntTensor).to(device)
        embedding = self._transformer(fixed_embedding, mask=fixed_mask, x_position=x_position_ids, y_position=y_position_ids, has_cls_token=self._cls_token is not None)

        if self._pool == 'mean':
            embedding = (embedding * (~fixed_mask).unsqueeze(-1)).sum(dim=1) / (~fixed_mask).sum(dim=1, keepdim=True)
        elif self._pool == 'token':
            embedding = embedding[:, 0]
        
        return embedding


# a gnn-based network based on dgl library
# TODO: test this
class GraphBasedCombinator(torch.nn.Module):
    def __init__(self, dim_features, num_layers, layer_type, n_head):
        super(GraphBasedCombinator, self).__init__()
        self._dim_features = dim_features
        self._num_layers = num_layers
        self.projector = torch.nn.Linear(self._dim_features, self._dim_features)
        self.layers = torch.nn.ModuleList()
        
        for i in range(num_layers):
            activation = torch.nn.GELU() if i != num_layers - 1 else None
            if layer_type == 'sage':
                self.layers.append(dgl.nn.pytorch.conv.SAGEConv(in_feats=self._dim_features, out_feats=self._dim_features, activation=activation, aggregator_type='mean'))
            elif layer_type == 'gcn':
                self.layers.append(dgl.nn.pytorch.conv.GraphConv(in_feats=self._dim_features, out_feats=self._dim_features, activation=activation))
            elif layer_type == 'gat':
                self.layers.append(dgl.nn.pytorch.conv.GATConv(in_feats=self._dim_features, out_feats=self._dim_features, num_heads=n_head, activation=activation))
            elif layer_type == 'gin':
                mlp = torch.nn.Sequential(
                    torch.nn.Linear(self._dim_features, self._dim_features),
                    torch.nn.ReLU(),
                    torch.nn.Linear(self._dim_features, self._dim_features)
                )
                self.layers.append(dgl.nn.pytorch.conv.GINConv(apply_func=mlp))
        
        self.max_pool = dgl.nn.MaxPooling()
        self.mean_pool = dgl.nn.AvgPooling()
        self.out_projection = torch.nn.Linear(self._dim_features*2, self._dim_features)

        self.path_attention_head = self.create_attn_gated(dim_features, dropout=True)
        self.path_rho = torch.nn.Sequential(*[torch.nn.Linear(dim_features, dim_features), torch.nn.ReLU()])
    
    def create_attn_gated(self, hidden_dim, dropout):

        class GatedAttention(torch.nn.Module):
            def __init__(self, in_feat = 1024, nhid = 256, norm=None, dropout = True, n_classes = 1, condition_enable=False, mutual_attention=False):
                r"""
                Attention Network with Sigmoid Gating (3 fc layers)

                args:
                    L (int): input feature dimension
                    D (int): hidden layer dimension
                    dropout (bool): whether to apply dropout (p = 0.25)
                    n_classes (int): number of classes
                """
                super(GatedAttention, self).__init__()
                self.attention_a = [
                    torch.nn.Linear(in_feat, nhid),
                    torch.nn.Tanh()]
                
                self.attention_b = [torch.nn.Linear(in_feat, nhid), torch.nn.Sigmoid()]
                if dropout:
                    self.attention_a.append(torch.nn.Dropout(0.25))
                    self.attention_b.append(torch.nn.Dropout(0.25))

                self.attention_a = torch.nn.Sequential(*self.attention_a)
                self.attention_b = torch.nn.Sequential(*self.attention_b)
                self.attention_c = torch.nn.Linear(nhid, n_classes)

                if condition_enable:
                    if not mutual_attention:
                        self.condition_network = torch.nn.Sequential(torch.nn.Linear(nhid, nhid), torch.nn.Sigmoid())
                    else:
                        raise NotImplementedError('needs the buttleneck implementation')
                        self.condition_network = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(nhid, nhid))
                        self.buttleneck = torch.nn.Linear(in_feat, nhid)

            def forward(self, graph, x, condition=None):
                a = self.attention_a(x)
                b = self.attention_b(x)
                A = a.mul(b)

                if condition is not None:
                    condition_attn = self.condition_network(condition) # n_graph_batch * nhid
                    condition_attn = torch.repeat_interleave(condition_attn, graph.batch_num_nodes(), dim=0) # n_nodes * nhid
                    if not self.mutual_attention:
                        A = A.mul(condition_attn)
                    else:
                        A = A.mul(torch.sigmoid((self.buttleneck(x) * condition_attn).sum(dim=-1)))

                A = self.attention_c(A)  # N x n_classes
                A_path = torch.transpose(A, 1, 0) # n_classes x N
                idx = 0
                output = []
                for n in graph.batch_num_nodes():
                    output.append(torch.mm(torch.nn.functional.softmax(A_path[..., idx:idx+n], dim=1, dtype=x.dtype), x[idx:idx+n:, ...]))
                    idx += n
                return torch.cat(output, dim=0)
        
        return GatedAttention(hidden_dim, hidden_dim, norm=None, dropout=dropout, n_classes=1)

    
    def forward(self, graph, x):
        device = graph.device
        final_batch_size = len(graph.batch_num_nodes())

        # Project embedding
        x = self.projector(x)

        for i, layer in enumerate(self.layers):
            embedding = layer(graph, x)
            if isinstance(layer, dgl.nn.pytorch.conv.GATConv):
                embedding = embedding.mean(dim=-2)

        embedding = self.path_attention_head(graph, embedding)
        embedding = self.path_rho(embedding)

        assert embedding.shape[0] == final_batch_size, f'batch size is different {embedding.shape[0]}, {final_batch_size}'
        return embedding



class RotaryTransformerCombinator(torch.nn.Module):
    def __init__(self, dim_features, n_head, num_layers, pool='mean'):
        super(RotaryTransformerCombinator, self).__init__()
        self._pool = pool
        self._dim_features = dim_features
        self.projector = torch.nn.Linear(self._dim_features, self._dim_features)
        self._transformer = models.rotary_transformer.RoPETransformer(num_layers, dim_features, n_head, dropout=0.1)
        self._cls_token = torch.nn.Parameter(torch.randn(1, 1, self._dim_features)) if self._pool == 'token' else None

    def forward(self, embedding, study_indexes, coord):
        device = embedding.device
        final_batch_size = len(torch.unique(study_indexes))
        study_indexes = study_indexes.type(torch.LongTensor).to(device)

        # Convert to batch-based
        max_n_dim = torch.max(torch.unique(study_indexes, return_counts=True)[1]).item()
        fixed_embedding = torch.zeros((final_batch_size, max_n_dim, self._dim_features)).to(device)
        fixed_mask = torch.ones((final_batch_size, max_n_dim), dtype=torch.bool).to(device)
        x_position_ids = torch.zeros((final_batch_size, max_n_dim), dtype=torch.int64).to(device)
        y_position_ids = torch.zeros((final_batch_size, max_n_dim), dtype=torch.int64).to(device)
        
        # Project embedding
        embedding = self.projector(embedding)

        # Fill in the fixed embedding
        for id in range(final_batch_size):
            valid_index = study_indexes == id
            assert valid_index.any(), 'There should be at least one valid index for each study.'
            fixed_embedding[id, :valid_index.sum()] = embedding[valid_index]
            fixed_mask[id, :valid_index.sum()] = False  # False where there's actual data
            x_position_ids[id, :valid_index.sum()] = coord[valid_index, 0]
            y_position_ids[id, :valid_index.sum()] = coord[valid_index, 1]

        # if truncate_len is not None and max_n_dim > truncate_len:
        #     for id in range(final_batch_size):
        #         valid_indexes = torch.where(fixed_mask[id] == False)[0]
        #         if len(valid_indexes) > truncate_len:
        #             random_seq_ids = valid_indexes[torch.randperm(len(valid_indexes))[:truncate_len].sort().values]
        #             fixed_embedding[id, :truncate_len] = fixed_embedding[id, random_seq_ids]
        #             fixed_mask[id, :truncate_len] = False
        #             x_position_ids[id, :truncate_len] = x_position_ids[id, random_seq_ids]
        #             y_position_ids[id, :truncate_len] = y_position_ids[id, random_seq_ids]
        #         else:
        #             fixed_embedding[id, :len(valid_indexes)] = fixed_embedding[id, valid_indexes]
        #             fixed_mask[id, :len(valid_indexes)] = False
        #             x_position_ids[id, :len(valid_indexes)] = x_position_ids[id, valid_indexes]
        #             y_position_ids[id, :len(valid_indexes)] = y_position_ids[id, valid_indexes]
        #     fixed_embedding = fixed_embedding[:, :truncate_len]
        #     fixed_mask = fixed_mask[:, :truncate_len]
        #     x_position_ids = x_position_ids[:, :truncate_len]
        #     y_position_ids = y_position_ids[:, :truncate_len]

        if self._cls_token is not None:
            cls_token = self._cls_token.repeat(final_batch_size, 1, 1)
            fixed_embedding = torch.cat((cls_token, fixed_embedding), dim=1)
            cls_mask = torch.zeros((final_batch_size, 1), dtype=torch.bool).to(device)  # False for cls token
            fixed_mask = torch.cat((cls_mask, fixed_mask), dim=1)

        # Pass through transformer
        embedding = self._transformer(fixed_embedding, mask=fixed_mask, position_width=x_position_ids, position_height=y_position_ids, has_cls_token=self._cls_token is not None)

        if self._pool == 'mean':
            embedding = (embedding * (~fixed_mask).unsqueeze(-1)).sum(dim=1) / (~fixed_mask).sum(dim=1, keepdim=True)
        elif self._pool == 'token':
            embedding = embedding[:, 0]

        return embedding