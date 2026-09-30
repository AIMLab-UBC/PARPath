import dgl
import torch

from data_workflow.histocartography_extension.graph_builder import FEATURES, EDGE_WEIGHT


def concat_edge_distance_features(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    with graph.local_scope():
        def message_func(edges):
            return {'m': edges.data[EDGE_WEIGHT]}

        def reduce_func(nodes):
            mean = nodes.mailbox['m'].mean(dim=1, keepdim=True)
            max = nodes.mailbox['m'].max(dim=1, keepdim=True)[0]
            min = nodes.mailbox['m'].min(dim=1, keepdim=True)[0]
            median = nodes.mailbox['m'].median(dim=1, keepdim=True)[0]
            std = nodes.mailbox['m'].std(dim=1, keepdim=True)
            return {'h': torch.cat((min, max, mean, median, std), dim=1)}

        graph.update_all(message_func, reduce_func)
        feat = graph.ndata['h']
    graph.ndata[FEATURES] = torch.cat((graph.ndata[FEATURES], feat, graph.in_degrees().view(-1, 1)), dim=1)
    return graph


def batch_fully_connected_graph(batch_num_nodes) -> dgl.DGLGraph:
    if isinstance(batch_num_nodes, torch.Tensor):
        device = batch_num_nodes.device
    else:
        batch_num_nodes = torch.tensor(batch_num_nodes)
        device = torch.device('cpu')

    src, dst = torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

    accumulated_nodes = 0
    for i in range(batch_num_nodes.size(0)):
        adj = torch.ones((batch_num_nodes[i], batch_num_nodes[i]), dtype=torch.long, device=device)
        csr = torch.nonzero(adj, as_tuple=True)
        src = torch.cat((src, csr[0] + accumulated_nodes))
        dst = torch.cat((dst, csr[1] + accumulated_nodes))
        accumulated_nodes += batch_num_nodes[i]
    
    graph = dgl.graph((src, dst), num_nodes=accumulated_nodes, device=device)
    graph.set_batch_num_nodes(batch_num_nodes)
    graph.set_batch_num_edges(batch_num_nodes * batch_num_nodes)
    return graph
