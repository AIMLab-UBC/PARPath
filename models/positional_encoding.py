from abc import abstractmethod
import torch
import torch.nn.functional
import torch.nn.parameter
import dgl.function

from data_workflow.histocartography_extension.graph_builder import FEATURES, NORM_CENTROID


def get_position_encoding(encoding_type, in_feat, out_feat):
    if encoding_type == 'concat':
        return ConcatPositionalEncoding(), in_feat + 2
    if encoding_type == 'randla':
        return RandLAPositionalEncoding(in_feat, out_feat), out_feat
    if encoding_type == 'randlanerf':
        return RandLANeRFPositionalEncoding(in_feat, out_feat), out_feat
    if encoding_type == 'randla_addition':
        return RandLAAdditionPositionalEncoding(in_feat, out_feat), in_feat
    if encoding_type == 'randla_addition_relative':
        return RelativeRandLAAdditionPositionalEncoding(in_feat, out_feat), in_feat
    if encoding_type == 'raw_concat':
        return RawConcatPosition(), 2
    if encoding_type == 'raw_randla':
        return RawRandlaPosition(in_feat, out_feat), out_feat
    return NonePositinEncoding(), in_feat


class PositionalEncoding(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, g, x):
        raise NotImplementedError('PositionalEncoding is an abstract class')


class NonePositinEncoding(PositionalEncoding):

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.parameter.Parameter(torch.FloatTensor(1))  # just to skip the weight init error
    
    def forward(self, g, x):
        return x


class ConcatPositionalEncoding(NonePositinEncoding):

    def __init__(self):
        super().__init__()

    def forward(self, g, x):
        x = torch.cat((x, g.ndata[NORM_CENTROID]), dim=-1)
        return x


class RawConcatPosition(ConcatPositionalEncoding):

    def __init__(self):
        super().__init__()
    
    def forward(self, g, x):
        return super().forward(g, torch.empty(0, device=x.device))


class OldRandLAPositionalEncoding(PositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__()
        # TODO: find a solution for batch normalization problem
        self._mlp1 = torch.nn.Sequential(torch.nn.Linear(in_feat, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.LeakyReLU(0.2))
        self.lse_mlp = torch.nn.Sequential(torch.nn.Linear(5, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.ReLU())

        self.aggregation_attention = torch.nn.Sequential(torch.nn.Linear(out_feat, out_feat, bias=False), torch.nn.Softmax(1))
        self.aggregation_mlp = torch.nn.Sequential(torch.nn.Linear(out_feat, out_feat), torch.nn.InstanceNorm1d(out_feat, momentum=0.99), torch.nn.ReLU())
        
    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        x = torch.cat((edges.src[NORM_CENTROID], norm, subtract/norm), dim=-1)
        return x

    # TODO: check the sizes in this function
    def _lse_message_func(self):
        def _local(edges):
            x = self._get_position_encoding(edges)
            # run mlp and concat with features
            return {'m': torch.cat((edges.src['h'], self.lse_mlp(x)), dim=-1)}
        return _local
    
    def _lse_reduce_func(self):
        def _local(nodes):
            # apply attention
            attn = self.aggregation_attention(nodes.mailbox['m']) * nodes.mailbox['m']
            # aggregate and pass through mlp
            return {'h': self.aggregation_mlp(attn.sum(dim=1))}
        return _local

    def forward(self, g, x):
        x = self._mlp1(x)
        g.ndata['h'] = x
        g.update_all(self._lse_message_func(), self._lse_reduce_func())
        x = torch.nn.functional.leaky_relu(g.ndata['h'])
        return x


class RandLAPositionalEncoding_withMultipleMLPs(PositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__()
        # TODO: find a solution for batch normalization problem
        self._mlp1 = torch.nn.Sequential(torch.nn.Linear(in_feat, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.LeakyReLU(0.2))
        self.lse_mlp = torch.nn.Sequential(torch.nn.Linear(5, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.ReLU())

        self.aggregation_attention = torch.nn.Sequential(torch.nn.Linear(out_feat, 1, bias=False), torch.nn.Softmax(1))
        self.aggregation_mlp = torch.nn.Sequential(torch.nn.InstanceNorm1d(out_feat, momentum=0.99), torch.nn.ReLU(), torch.nn.Linear(out_feat, out_feat))
        
    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        x = torch.cat((edges.src[NORM_CENTROID], norm, subtract/norm), dim=-1)
        return x

    # TODO: check the sizes in this function
    def _lse_message_func(self):
        def _local(edges):
            x = self._get_position_encoding(edges)
            # run mlp and concat with features
            return {'m': torch.cat((edges.src['h'], self.lse_mlp(x)), dim=-1)}
        return _local
    
    def _lse_reduce_func(self):
        def _local(nodes):
            # apply attention
            attn = self.aggregation_attention(nodes.mailbox['m']) * nodes.mailbox['m']
            # aggregate and pass through mlp
            return {'h': self.aggregation_mlp(attn.sum(dim=1))}
        return _local

    def forward(self, g, x):
        x = self._mlp1(x)
        g.ndata['h'] = x
        g.update_all(self._lse_message_func(), self._lse_reduce_func())
        x = torch.nn.functional.leaky_relu(g.ndata['h'])
        return x
    

class RandLAPositionalEncoding(PositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__()
        # TODO: find a solution for batch normalization problem
        self._mlp1 = torch.nn.Sequential(torch.nn.Linear(in_feat, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.LeakyReLU(0.2))
        self.lse_mlp = torch.nn.Sequential(torch.nn.Linear(5, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.ReLU())

        self.aggregation_attention = torch.nn.Sequential(torch.nn.Linear(out_feat, 1, bias=False), torch.nn.Softmax(1))
        self.aggregation_mlp = torch.nn.Sequential(torch.nn.InstanceNorm1d(out_feat, momentum=0.99), torch.nn.ReLU(), torch.nn.Linear(out_feat, out_feat))
        
    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        x = torch.cat((edges.src[NORM_CENTROID], norm, subtract/norm), dim=-1)
        return x

    # TODO: check the sizes in this function
    def _lse_message_func(self):
        def _local(edges):
            pos_encode = self._get_position_encoding(edges)
            # run mlp and concat with features
            return {'m': torch.cat((edges.src['h'], self.lse_mlp(pos_encode)), dim=-1)}
        return _local
    
    def _lse_reduce_func(self):
        def _local(nodes):
            # apply attention
            attn = self.aggregation_attention(nodes.mailbox['m']) * nodes.mailbox['m']
            # aggregate and pass through mlp
            return {'h': self.aggregation_mlp(attn.sum(dim=1))}
        return _local

    def forward(self, g, x):
        with g.local_scope():
            x = self._mlp1(x)
            g.ndata['h'] = x
            g.update_all(self._lse_message_func(), self._lse_reduce_func())
            x = torch.nn.functional.leaky_relu(g.ndata['h'])
            return x
    

class RandLAAdditionPositionalEncoding(PositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__()
        # TODO: find a solution for batch normalization problem
        self.lse_mlp = torch.nn.Linear(5, out_feat)

        self.aggregation_attention = torch.nn.Sequential(torch.nn.Linear(out_feat, 1, bias=False), torch.nn.Softmax(1))
        self.aggregation_mlp = torch.nn.Linear(out_feat, out_feat)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.lse_mlp.weight)
        torch.nn.init.zeros_(self.lse_mlp.bias)

        torch.nn.init.xavier_uniform_(self.aggregation_attention[0].weight)
        torch.nn.init.xavier_uniform_(self.aggregation_mlp.weight)
        torch.nn.init.zeros_(self.aggregation_mlp.bias)
        

    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        x = torch.cat((edges.src[NORM_CENTROID], norm, subtract/norm), dim=-1)
        return x

    # TODO: check the sizes in this function
    def _lse_message_func(self):
        def _local(edges):
            pos_encode = self._get_position_encoding(edges)
            # run mlp and concat with features
            return {'m': self.lse_mlp(pos_encode)}
        return _local
    
    def _lse_reduce_func(self):
        def _local(nodes):
            # apply attention
            attn = self.aggregation_attention(torch.nn.functional.gelu(nodes.mailbox['m'])) * nodes.mailbox['m']
            # aggregate and pass through mlp
            return {'h': self.aggregation_mlp(torch.nn.functional.gelu(attn.sum(dim=1)))}
        return _local

    def forward(self, g, x):
        with g.local_scope():
            g.update_all(self._lse_message_func(), self._lse_reduce_func())
            x = x + g.dstdata['h']
            return x

class RelativeRandLAAdditionPositionalEncoding(RandLAAdditionPositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__(in_feat, out_feat)
        self.lse_mlp = torch.nn.Linear(3, out_feat)
    
    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)
        x = torch.cat((norm, subtract/norm), dim=-1)
        return x


class RawRandlaPosition(RandLAAdditionPositionalEncoding):
    
    def __init__(self, in_feat, out_feat):
        super().__init__(in_feat, out_feat)

    def forward(self, g, x):
        return super().forward(g, torch.zeros_like(x, device=x.device))


class RandLANeRFPositionalEncoding(RandLAPositionalEncoding):

    def __init__(self, in_feat, out_feat):
        super().__init__(in_feat, out_feat)
        self.freq_size = 10
        self.freq_fns = [torch.sin, torch.cos]
        self.lse_mlp = torch.nn.Sequential(torch.nn.Linear(3+len(self.freq_fns)*self.freq_size*2, out_feat//2), torch.nn.InstanceNorm1d(out_feat//2, momentum=0.99), torch.nn.ReLU())

    def _get_position_encoding(self, edges):
        device = edges.dst[NORM_CENTROID].device
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        direction = subtract/norm
        freq = 2**torch.arange(self.freq_size, device=device)
        emd = [fn(direction.view(-1, 1) * freq).view(-1, 2*self.freq_size) for fn in self.freq_fns]
        emd = torch.cat(emd, dim=-1)
        x = torch.cat((edges.src[NORM_CENTROID], norm, emd), dim=-1)
        return x
    


## Position Encoding as a Convolution Layer
class RandlaGraphConv(torch.nn.Module):

    def __init__(self, in_feat, out_feat):
        super().__init__()
        # TODO: find a solution for batch normalization problem
        # self.pre_mlp = torch.nn.Sequential(torch.nn.Linear(in_feat, out_feat//2), torch.nn.BatchNorm1d(out_feat//2))
        # self.lse_mlp = torch.nn.Sequential(torch.nn.Linear(5, out_feat//2), torch.nn.BatchNorm1d(out_feat//2))

        self.pre_mlp = torch.nn.Linear(in_feat, out_feat, bias=True)
        self.lse_mlp = torch.nn.Linear(5, out_feat, bias=True)
        # self.combine_mlp = torch.nn.Linear(out_feat*2, out_feat, bias=False)
        # self.bias = torch.nn.Parameter(torch.zeros(out_feat))

        # self.bn = torch.nn.BatchNorm1d(out_feat)
        # self.pre_mlp = torch.nn.Sequential(torch.nn.Linear(in_feat, out_feat), torch.nn.BatchNorm1d(out_feat))

        # self.aggregation_attention = torch.nn.Sequential(torch.nn.Linear(out_feat, 1, bias=False), torch.nn.Softmax(1))
        # self.aggregation_mlp = torch.nn.Sequential(torch.nn.InstanceNorm1d(out_feat, momentum=0.99), torch.nn.ReLU(), torch.nn.Linear(out_feat, out_feat))
        self.reset_parameters()
    
    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.pre_mlp.weight)
        torch.nn.init.xavier_uniform_(self.lse_mlp.weight)
        # torch.nn.init.zeros_(self.bias)

    def _get_position_encoding(self, edges):
        subtract = edges.dst[NORM_CENTROID] - edges.src[NORM_CENTROID]
        norm = torch.norm(subtract, p=2, dim=-1, keepdim=True)
        norm = norm + (norm == 0)  # just to account for self-loops
        x = torch.cat((edges.src[NORM_CENTROID], norm, subtract/norm), dim=-1)
        return x

    # TODO: check the sizes in this function
    def _lse_message_func(self):
        def _local(edges):
            pos_encode = self._get_position_encoding(edges)
            # run mlp and concat with features
            edge_weight = edges.data.get('_w', torch.ones(edges.src['h'].shape[0], device=edges.src['h'].device))
            # x = torch.cat((edges.src['h'], self.lse_mlp(pos_encode)), dim=-1)
            x = edges.src['h'] + self.lse_mlp(pos_encode)
            return {'m': x * edge_weight.view(-1, 1)}
            x = self.bn(x)
            x = torch.nn.functional.leaky_relu(x)
            return {'m': self.combine_mlp(x) * edge_weight.view(-1, 1)}
            # return {'m': (edges.src['h'] + self.lse_mlp(pos_encode)) * edge_weight.view(-1, 1)}
            # return {'m': (edges.src['h']) * edge_weight.view(-1, 1)}
        return _local
    
    def forward(self, g, x, edge_weight=None):
        with g.local_scope():
            if edge_weight is not None:
                assert edge_weight.shape[0] == g.number_of_edges()
                g.edata['_w'] = edge_weight
            x = self.pre_mlp(x)
            g.ndata['h'] = x
            g.update_all(self._lse_message_func(), dgl.function.sum(msg='m', out='h'))
            # g.update_all(dgl.function.u_mul_e('h', '_w', 'm'), dgl.function.sum(msg='m', out='h'))
            # g.dstdata['h'] = self.pre_mlp(g.dstdata['h'])
            x = g.dstdata['h']
            # x = self.bn(x)
            return x# + self.bias