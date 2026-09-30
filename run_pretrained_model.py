import argparse
import json
import os
import pandas as pd
import torch
from data_workflow.meta_data.folding import get_folded_study_ids
import models
import dgl
from dgl.dataloading import GraphCollator
import dataset.multi_modal_dataset
import data_workflow.meta_data.meta_data as meta_data
from tqdm import tqdm
import utils.utils


main_args = argparse.ArgumentParser(description='COPILOT')
main_args.add_argument('--device', type=str, default='cuda', help='cuda, cpu')
main_args.add_argument('--saved_path_root', type=str, default=None, help='saved path root')
main_args.add_argument('--do_explanation', type=utils.utils.bool_flag, default=False, help='do explanation')
main_args.add_argument('--dataset_unique_name', type=str, default=None, help='unique dataset name')
main_args.add_argument('--save_dir', type=str, default=None, help='save dir')
main_args.add_argument('--data_dir', type=str, default=None, help='data dir')
main_args.add_argument('--dataset_name', type=str, default=None, help='dataset name')
main_args.add_argument('--fold', type=int, default=None, help='fold number')
main_args.add_argument('--seed', type=int, default=None, help='seed number')

main_args = main_args.parse_args()

device = main_args.device
SAVED_PATH_ROOT = main_args.saved_path_root
DO_EXPLANATION = main_args.do_explanation
DATASET_UNIQUE_NAME = main_args.dataset_unique_name
SAVE_DIR = main_args.save_dir
DATA_DIR = main_args.data_dir
DATASET_NAME = main_args.dataset_name
fold = main_args.fold
seed = main_args.seed



class GraphCollator(GraphCollator):
    def collate(self, items):
        if items[0] is None:
            return None
        return super().collate(items)


class COPILOT(torch.nn.Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.modalities = self.args.modalities
        self.models_dict = self.create_model()
        self.single_modal_combinator, self.combinator, self.multi_modal_normalizer = self.setup_modules()
        self.eval()

    def setup_modules(self):
        single_modal_combinator = self.create_single_modal_combinator()
        combinator = self.create_combinator(self.args.graph_dim)
        multi_modal_normalizer = self.create_norm_layer(self.args.multi_mode_norm, self.args.graph_dim)
        if self.args.mid_relu and self.args.single_modal_combinator_type != 'average':
            multi_modal_normalizer = torch.nn.Sequential(multi_modal_normalizer, torch.nn.ReLU())
        return single_modal_combinator, combinator, multi_modal_normalizer

    def forward(self, data, batch_size):
        multi_modal_embedding = torch.empty(0).to(device)
        for s in data:
            model = self.models_dict[s]
            graphs, censor, partial, survtime, interval, cls_field, study_ids = data[s]
            model = model.to(device)

            if isinstance(graphs, list):
                embedding = []
                for g in graphs:
                    embedding_m, _, _ = model(g.to(device))
                    embedding.append(embedding_m)
                embedding = torch.cat(embedding, dim=0)
            else:
                embedding, _, _ = model(graphs.to(device))
            assert embedding.shape[0] == batch_size, 'batch size mismatch {} {}'.format(embedding.shape[0], batch_size)

            sequential_study_ids = study_ids.new_zeros(study_ids.shape) # just to reset the study ids in a sequential manner
            output = self.single_modal_combinator[s](embedding, sequential_study_ids)
            multi_modal_embedding = torch.cat((multi_modal_embedding, output.unsqueeze(1)), dim=1)
        multi_modal_embedding = self.multi_modal_normalizer(multi_modal_embedding)
        pred = self.combinator(multi_modal_embedding)

        if self.args.interval_loss == 'chen':
            pred = -torch.sum(torch.cumprod(1 - pred, dim=1), dim=1)
        elif self.args.interval_loss == 'hierarchical' or self.args.interval_loss == 'double hierarchical':
            pred = pred[0]
        return pred


    def load(self, file_path):
        data = torch.load(file_path, map_location=torch.device('cpu'))

        # models
        for s in self.models_dict:
            state = data['model_dict'][s]
            if 'module' in list(state.keys())[0]:
                state = {k.replace('module.', ''): v for k, v in state.items()}
            print(self.models_dict[s].load_state_dict(state))

        # combinator
        state = data['combinator']
        if 'module' in list(state.keys())[0]:
            state = {k.replace('module.', ''): v for k, v in state.items()}
        print(self.combinator.load_state_dict(state))

        # single modal combinator
        state = data['single_modal_combinator']
        if 'module' in list(state.keys())[0]:
            state = {k.replace('module.', ''): v for k, v in state.items()}
        print(self.single_modal_combinator.load_state_dict(state))


    def create_model(self):
        if self.args.arch == 'pathomic':
            model_name = models.gnn.PathomicGraphNet if self.args.hetero_type_count is None else models.gnn.PathomicGraphNetHetero

        shared_module_weights = None
        if self.args.weight_sharing:
            shared_module_weights = [
                {
                    'neigh_shared_weight': torch.nn.Linear(self.args.input_dim, 128, bias=False),
                    'self_shared_weight': torch.nn.Linear(self.args.input_dim, 128, bias=False),
                },
            ]

        def inline_creator():
            # ntypes = utils.utils.generate_node_types(self.args.hetero_type_count)
            # etypes = utils.utils.generate_edge_types(self.args.hetero_type_count)
            if self.args.arch == 'gnntransformer':
                return models.gnn.GNNTransformer(in_feat=self.args.input_dim, hidden_feat=128, n_head=1, n_layer=3, position_encoding=self.args.position_encoding, dynamic_graph=self.args.dynamic_graph)

            return model_name(features=self.args.input_dim,
                              weight_sharing=self.args.weight_sharing, node_type_count=self.args.hetero_type_count,
                              edge_weighting=self.args.edge_weighting, conv_type=self.args.conv_type,
                              learnable_skip_connection=self.args.learnable_skip_connection,
                              shared_module_weights=shared_module_weights, position_encoding=self.args.position_encoding, preconv=self.args.preconv,
                              dynamic_graph=self.args.dynamic_graph, dynamic_graph_expansion_scale=self.args.dynamic_graph_expansion_scale,
                              expansion_pos_encoding=self.args.expansion_pos_encoding, pair_norm=self.args.pair_norm, pooling_type=self.args.pooling_type,
                              pooling_ratio=self.args.pooling_ratio, layer_sharing=self.args.layer_sharing, gated_attention=self.args.gated_attention,
                              intra_sharing=self.args.intra_sharing, extra_layer=self.args.extra_layer,
                              expansion_dim_factor=self.args.expansion_dim_factor, plot_graph=self.args.plot_graph, similarity_encoding=self.args.similarity_encoding,
                              hierarchical_attention=self.args.hierarchical_attention, n_layers=self.args.n_layers, fully_connected=self.args.fully_connected,
                              nhid=self.args.nhid, grph_dim=self.args.graph_dim, multi_block=self.args.multi_block, single_layer_preconv=self.args.single_layer_preconv,
                              mutual_waterfall=self.args.mutual_waterfall, normalization_factor=meta_data.normalization_factor(self.args.dataset_name))

        shared_model = inline_creator()
        model_dict = torch.nn.ModuleDict({})
        for s in self.args.modalities:
            model_dict[s] = shared_model if self.args.multi_modal_weight_sharing else inline_creator()
        return model_dict

    def create_single_modal_combinator(self):
        # IN_FEATURE_SIZE = 128

        def _inside_create():
            if self.args.single_modal_combinator_type == 'average':
                return models.single_modal_combinator.AverageCombinator()
            if self.args.single_modal_combinator_type == 'attention':
                return models.single_modal_combinator.AttentionCombinator(dim_features=self.args.graph_dim)
            if self.args.single_modal_combinator_type == 'transformer':
                return models.single_modal_combinator.TransformerCombinator(dim_features=self.args.graph_dim, n_head=1)
            if self.args.single_modal_combinator_type == 'max':
                return models.single_modal_combinator.MaxCombinator()
            if self.args.single_modal_combinator_type == 'linear':
                return models.single_modal_combinator.Linear(dim_features=self.args.graph_dim)
            raise RuntimeError('invalid single modal combinator type ', self.args.single_modal_combinator_type)

        if self.args.single_combinator_weight_sharing:
            shared = _inside_create()
            return torch.nn.ModuleDict({s: shared for s in self.args.modalities})
        else:
            return torch.nn.ModuleDict({s: _inside_create() for s in self.args.modalities})

    def create_combinator(self, in_features):
        if self.args.combinator_type == 'simple':
            return models.multi_modal_combinator.SimpleCombinator(mode_in_features=in_features,
                                                                  mode_count=len(self.args.modalities),
                                                                  weight_sharing=self.args.combinator_weight_sharing,
                                                                  interval_type=self.args.interval_loss,
                                                                  bin_count=self.args.bin_count)
        elif self.args.combinator_type == 'attention':
            return models.multi_modal_combinator.ModalityAttentionCombinator(mode_in_features=in_features,
                                                                             weight_sharing=self.args.combinator_weight_sharing,
                                                                             interval_type=self.args.interval_loss,
                                                                             bin_count=self.args.bin_count)
        elif self.args.combinator_type == 'transformer':
            return models.multi_modal_combinator.TransformerCombinator(mode_in_features=in_features,
                                                                       weight_sharing=self.args.combinator_weight_sharing,
                                                                       cls_token=self.args.transformer_cls_token,
                                                                       pool=self.args.transformer_pool,
                                                                       n_head=self.args.transformer_n_head,
                                                                       interval_type=self.args.interval_loss,
                                                                       bin_count=self.args.bin_count)
        raise RuntimeError('Combinator type was not expected')

    def create_norm_layer(self, norm_type, n_feat):
        if norm_type is None:
            return torch.nn.Identity()
        if norm_type == 'batch':
            class RotatedBatchNorm1d(torch.nn.BatchNorm1d):
                def __init__(self, *args, **kwargs):
                    super(RotatedBatchNorm1d, self).__init__(*args, **kwargs)

                def forward(self, x):
                    x = torch.permute(x, (0, 2, 1))
                    x = super().forward(x)
                    x = torch.permute(x, (0, 2, 1))
                    return x

            return RotatedBatchNorm1d(n_feat)
        if norm_type == 'instance':
            return torch.nn.InstanceNorm1d(n_feat)
        if norm_type == 'layer':
            return torch.nn.LayerNorm(n_feat)


def get_collate_fn(args):

    def collate(batch):
        real_dict = {}
        for s in args.modalities:
            if s not in real_dict:
                real_dict[s] = []
            for elem in batch:
                real_dict[s] += elem[s]
        col = GraphCollator().collate
    #            print('collate ', real_dict, flush=True)
        new_batch = {k: col(v) for k, v in real_dict.items()}
        return new_batch

    return collate


def main():

    os.makedirs(f'pretrained_results/{DATASET_NAME}/graphs', exist_ok=True)
    df = pd.DataFrame(columns=['study_id', 'hazard', 'seed', 'fold'])

    import utils.utils
    utils.utils.set_seeds(seed)

    print('fold: ', fold, 'seed: ', seed)
    saved_path_root = os.path.join(SAVED_PATH_ROOT, 'fold_{}_seed_{}'.format(fold, seed))
    with open(os.path.join(saved_path_root, 'config.json'), 'r') as f:
        data = json.load(f)

    args = argparse.Namespace(**data)
    # args.dataset = DATASET_NAME
    
    model = COPILOT(args)
    model.load(os.path.join(saved_path_root, 'final_model.pt'))
    model = model.to(device)
    model = model.eval()

    graph_dataset = dataset.multi_modal_dataset.MultiModalGraphDataset(name=DATASET_UNIQUE_NAME,
                                                                    save_dir=SAVE_DIR,
                                                                    raw_dir=DATA_DIR,
                                                                    runtime_transforms=None,
                                                                    runtime_instance_transform=None,
                                                                    cache=True,
                                                                    show_bar=True,
                                                                    slide_types=args.modalities,
                                                                    subtypes=args.subtypes,
                                                                    distance_feature=args.distance_feature,
                                                                    bin_count=args.bin_count,
                                                                    hetero_type_count=args.hetero_type_count,
                                                                    dataset_name=DATASET_NAME)
    

    dataloader = dgl.dataloading.GraphDataLoader(graph_dataset, batch_size=1, drop_last=False, shuffle=False, num_workers=0, use_ddp=False, collate_fn=get_collate_fn(args))
    print('data loader size ', len(dataloader))

    valid_test_study_ids = get_folded_study_ids(None, NUM_FOLDS, DATASET_NAME, False) if DATASET_NAME == args.dataset_name else None
    valid_test_study_ids = valid_test_study_ids[fold][1] if valid_test_study_ids is not None else None

    for i, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
        *_, study_ids = batch['he']
        study_id = study_ids[0].item()

        print('processing study id of ', study_id)

        if valid_test_study_ids is not None and study_id not in valid_test_study_ids:
            continue

        all_graphs = dgl.unbatch(batch['he'][0])

        size = 10
        batched_graphs = []
        for i in range(0, len(all_graphs), size):
            print(i, i+size, len(all_graphs))
            batched_graphs.append(dgl.batch(all_graphs[i:min(i+size, len(all_graphs))]))
        batch['he'][0] = batched_graphs

        if DO_EXPLANATION:
            # Salience maps are computed for each class
            model.eval()
            model.zero_grad()

            for j in range(len(batch['he'][0])):
                batch['he'][0][j].ndata['feat'].requires_grad = True

            output = model(batch)
            output.backward(retain_graph=True)

            # crop outliers
            gradients = [g.ndata['feat'].grad for g in batch['he'][0]]
            gradients = torch.cat(gradients)
            gradients = torch.abs(gradients).sum(dim=1)

            # mean = gradients.mean()
            # std = gradients.std()
            # node_importance = torch.clip(gradients, max=mean + 2 * std)
            node_importance = node_importance / node_importance.max()

            combined_graph = dgl.batch(all_graphs)
            combined_graph.ndata['importance'] = node_importance
            all_graphs = dgl.unbatch(combined_graph)
            print('node importance ', node_importance)

        with torch.no_grad():
            pred = model(batch, len(all_graphs))
            hazard = pred.item()
            print('study_id', study_id, 'hazard', hazard, 'seed', seed, 'fold', fold)
            df = pd.concat([df, pd.DataFrame({'study_id': [study_id], 'hazard': [hazard], 'seed': [seed], 'fold': [fold]})])

    output_dir = os.path.join(f'pretrained_results/{DATASET_NAME}', f'{os.path.basename(SAVED_PATH_ROOT)}')
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, f'fold_{fold}_seed_{seed}.csv'), index=False)

if __name__ == '__main__':
    main()
