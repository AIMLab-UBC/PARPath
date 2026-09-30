import argparse
import copy
import os

import dgl.dataloading
import numpy as np
import torch
import torch.nn.functional
from dgl.dataloading import GraphCollator

import dataset.multi_modal_dataset
import models.gnn
import models.loss
import models.multi_modal_combinator
import models.single_modal_combinator
import models.utils
import utils.distributed
import utils.monitoring
import utils.utils
import utils
import json

import time as time_os
import random
import data_workflow.meta_data.meta_data as meta_data

from torch.cuda.amp import GradScaler
from torch.amp import autocast


# IN_FEATURE_SIZE = 128
FAST_VALIDATION = False


torch.multiprocessing.set_sharing_strategy('file_system')

# patch_feature_extractor = PatchFeatureExtractor('resnet34', device='cuda', patch_size=224)

class GraphCollator(GraphCollator):
    def collate(self, items):
        if items[0] is None:
            return None
        return super().collate(items)


class Trainer:

    def __init__(self):
        self.parse_args()
        utils.distributed.init_distributed_mode(self.args)
        self.monitoring = utils.monitoring.Monitoring(vars(self.args), project_name='HE-GNN' if self.args.task == 'survival' else 'HE-GNN-classification')
        utils.utils.set_seeds(self.args.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)  # for reproducebility purposes
        self._model_dict = self.create_model()
        self.args.batch_size = int(self.args.batch_size / utils.distributed.get_world_size())
        print('world size ', utils.distributed.get_world_size())

    def train(self):
        validation_metrics = []
        # generate_transform = lambda g: utils.utils.homo_to_hetero(g, node_type_count=self.args.hetero_type_count)
        runtime_transforms = self._get_runtime_transforms()

        assert self.args.train_only_transform, "because of the complications in handling the transforms, I have disabled this"
        print('load the dataset', flush=True)
        instance_transform = [lambda gs: random.sample(gs, min(len(gs), int(self.args.instance_drop * len(gs)) if self.args.instance_drop <= 1.0 else int(self.args.instance_drop))) if self.args.instance_drop is not None else gs]
        graph_dataset = dataset.multi_modal_dataset.MultiModalGraphDataset(name=self.args.dataset_unique_name,
                                                                           save_dir=self.args.dataset_save_dir,
                                                                           raw_dir=self.args.data_dir,
                                                                           # transforms=generate_transform,
                                                                           runtime_transforms=runtime_transforms if not self.args.train_only_transform else None,
                                                                           runtime_instance_transform=instance_transform if not self.args.train_only_transform else None,
                                                                           cache=self.args.cache,
                                                                           show_bar=True,
                                                                           slide_types=self.args.modalities,
                                                                           subtypes=self.args.subtypes,
                                                                           distance_feature=self.args.distance_feature,
                                                                           bin_count=self.args.bin_count,
                                                                           hetero_type_count=self.args.hetero_type_count,
                                                                           dataset_name=self.args.dataset_name,
                                                                           fixed_cache_size=self.args.fixed_cache_size,
                                                                           classification_field=self.args.classification_field,
                                                                           enable_lazy_graph=self.args.enable_lazy_graph,
                                                                           lazy_slide_path=self.args.lazy_slide_path,)
        print('split the dataset', flush=True)

        # NOTE: set the instance transform to get one sample for fast processing; this has to be counterparted with a set_instance_transform(None) to get the full dataset
        org_instance_transform = graph_dataset.get_instance_transform()
        graph_dataset.set_instance_transform(lambda x: [x[0]])
        folds = dataset.multi_modal_dataset.k_fold_split_dataset(graph_dataset, self.args.fold,
                                                                 self.args.batch_censor_portion, self.args.heldout, cls_field=self.args.classification_field, trial_run=self.args.trial_run)
        
        print('get the heldout set', flush=True)
        start_fold = 0
        if self.args.fold_number is not None:
            folds = [folds[self.args.fold_number]]
            start_fold = self.args.fold_number

        heldout_folds = dataset.multi_modal_dataset.get_heldout_folds(graph_dataset) if self.args.heldout else {}

        if self.args.external_heldout:
            if not isinstance(self.args.external_heldout, list):
                self.args.external_heldout = [self.args.external_heldout]
            
            print('**************************', self.args.external_heldout, flush=True)
            for heldout in self.args.external_heldout:

                if FAST_VALIDATION:
                    heldout_folds[heldout] = dataset.multi_modal_dataset.FastValidationDataset(
                        root_dir=self.args.dataset_save_dir.replace(self.args.dataset_name, heldout),
                        dataset_name=heldout,
                        valid_study_ids=None,
                        modality_name='he',
                    )
                else:
                    heldout_folds[heldout] = dataset.multi_modal_dataset.MultiModalGraphDataset(
                        name=self.args.dataset_unique_name.replace(self.args.dataset_name, heldout),
                        save_dir=self.args.dataset_save_dir.replace(self.args.dataset_name, heldout),
                        raw_dir=self.args.data_dir.replace(self.args.dataset_name, heldout),
                        runtime_transforms=runtime_transforms if not self.args.train_only_transform else None,
                        runtime_instance_transform=instance_transform if not self.args.train_only_transform else None,
                        cache=self.args.cache,
                        show_bar=True,
                        slide_types=self.args.modalities,
                        subtypes=self.args.subtypes,
                        distance_feature=self.args.distance_feature,
                        bin_count=self.args.bin_count,
                        hetero_type_count=self.args.hetero_type_count,
                        dataset_name=heldout,
                        fixed_cache_size=self.args.fixed_cache_size,
                        classification_field=self.args.classification_field,)
            
                    # NOTE: I don't think we need to use this line. just used to prevent unpredicatable errors
                    heldout_folds[heldout] = dataset.multi_modal_dataset.MultiModalGraphSubDataset(heldout_folds[heldout], heldout_folds[heldout].study_ids)

                    # NOTE: set the instance transform to None for complete processing; this is done here to affect both the dataset 
                    heldout_folds[heldout].set_instance_transform(None)

        def collate(batch):
            if self.args.enable_lazy_graph:
                return batch
            real_dict = {}
            for s in self.args.modalities:
                if s not in real_dict:
                    real_dict[s] = []
                for elem in batch:
                    real_dict[s] += elem[s]
            col = GraphCollator().collate
            new_batch = {k: col(v) for k, v in real_dict.items()}
            return new_batch

        if FAST_VALIDATION:
            heldout_loaders = heldout_folds
        else:
            heldout_loaders = {k: dgl.dataloading.GraphDataLoader(v, batch_size=self.args.heldout_batch_size, drop_last=False, shuffle=True, num_workers=self.args.heldout_worker_count, collate_fn=collate) for k, v in heldout_folds.items()} if heldout_folds else {}

        for i, (train_dataset, test_dataset) in enumerate(folds, start=start_fold):
            print('get the heldout set', flush=True)

            # get the full dataset first
            train_dataset.set_instance_transform(None)

            if FAST_VALIDATION:
                test_dataset = dataset.multi_modal_dataset.FastValidationDataset(
                    root_dir=self.args.dataset_save_dir,
                    dataset_name=self.args.dataset_name,
                    valid_study_ids=test_dataset.study_ids,
                    modality_name='he',
                )
            else:
                test_dataset.set_instance_transform(None)

            # now, set the transform for the training set
            if self.args.train_only_transform:
                train_dataset.set_transform(runtime_transforms)
                train_dataset.set_instance_transform(instance_transform)

            print('load the train loader', flush=True)
            train_loader = dgl.dataloading.GraphDataLoader(train_dataset, batch_size=self.args.batch_size,
                                                           drop_last=False, shuffle=True,
                                                           num_workers=self.args.worker_count,
                                                           use_ddp=self.args.distributed,
                                                           collate_fn=collate,
                                                            #    pin_memory=True,
                                                            #    persistent_workers=True,
                                                            #    prefetch_factor=5,
                                                           )
            
            print('load the test loader', flush=True)
            if test_dataset is None:
                test_loader = None
            else:
                if FAST_VALIDATION:
                    test_loader = test_dataset
                else:
                    test_loader = dgl.dataloading.GraphDataLoader(test_dataset, batch_size=self.args.test_batch_size,
                                                                drop_last=False, shuffle=True,
                                                                num_workers=self.args.test_worker_count,
                                                                collate_fn=collate)

            validation_metrics.append(self._train_fold(train_loader, test_loader, heldout_loaders, i))
        print('full fold validation metrics', validation_metrics, flush=True)

    def backward(self, scaler, loss, optimizer):
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    def _get_runtime_transforms(self):
        from data_workflow.histocartography_extension.graph_builder import NORM_CENTROID

        def rotate(g):
            if not self.args.rotation_aug:
                return g
            if g is None:
                return None
            # rotate with a random angle
            phi = torch.tensor(np.random.uniform(low=0, high=2) * np.pi)
            s = torch.sin(phi)
            c = torch.cos(phi)
            rot = torch.stack([torch.stack([c, -s]),
                            torch.stack([s, c])])

            g.ndata[NORM_CENTROID] = g.ndata[NORM_CENTROID] @ rot.t()
            return g

        def neighbor_sampling(g):
            if not self.args.neighbor_sampling:
                return g
            if g is None:
                return g
            
            assert self.args.node_drop > 1.0
            num_to_keep = int(self.args.node_drop)
            
            node_keep = torch.randperm(g.num_nodes())[:num_to_keep]
            g = dgl.sampling.sample_neighbors(g, node_keep, fanout=self.args.dynamic_graph-2 if self.args.dynamic_graph is not None and self.args.dynamic_graph > 2 else -1)
            g = utils.utils.remove_isolated_nodes(g)
            return g
        
        def node_drop_fn(g):
            if not self.args.node_drop:
                return g
            if g is None:
                return None
            # drop with a random probability
            if self.args.node_drop < 1.0:
                num_to_remove = int(self.args.node_drop * g.num_nodes())
            else:
                num_to_remove = max(int(g.num_nodes() - self.args.node_drop), 0)

            if num_to_remove == 0:
                return g
            
            node_drop = torch.randperm(g.num_nodes())[:num_to_remove]
            g = dgl.remove_nodes(g, node_drop)
            return g

        # runtime_transforms = [lambda g: dgl.DropNode(self.args.node_drop)(g) if self.args.node_drop else g]
        runtime_transforms = [lambda g: node_drop_fn(g) if self.args.node_drop and not self.args.neighbor_sampling else neighbor_sampling(g) if self.args.node_drop and self.args.neighbor_sampling else g]

#        if self.args.instance_drop is not None:
#            runtime_transforms.append(lambda g: None if np.random.rand() < self.args.instance_drop else g)
        runtime_transforms.append(rotate)
        return runtime_transforms

    def _train_fold(self, train_loader, test_loader, heldout_loaders, fold_number):
        #models_dict = torch.nn.ModuleDict({s: copy.deepcopy(m) for s, m in self._model_dict.items()})

        print('train fold', flush=True)
        amp_enabled = self.args.amp_type in (torch.float16, torch.bfloat16)
        device_type = 'cuda' if self.args.cuda else 'cpu'

        models_dict = self._model_dict
        single_modal_combinator = self._create_single_modal_combinator()
        multi_modal_normalizer = self._create_norm_layer(self.args.multi_mode_norm, self.args.graph_dim)
        if self.args.mid_relu and self.args.single_modal_combinator_type != 'average':
            multi_modal_normalizer = torch.nn.Sequential(multi_modal_normalizer, torch.nn.ReLU())
        combinator = self._create_combinator(self.args.graph_dim)
        params = list(combinator.parameters()) + list(multi_modal_normalizer.parameters())
        for _, m in models_dict.items():
            params += list(m.parameters())
        for _, m in single_modal_combinator.items():
            params += list(m.parameters())
        params = set(params)

        params_count = sum(p.numel() for p in params if p.requires_grad)
        print(f'parameter count is {params_count}', flush=True)

        optimizer = self._set_optimizer(params)
        scheduler = self._set_scheduler(optimizer)

        if self.args.temprature:
            self.temp = np.linspace(2, 0.7, self.args.iteration)
        else:
            self.temp = np.linspace(1, 1, self.args.iteration)

        if self.args.cuda:
            # single_modal_combinator = single_modal_combinator.cuda()
            combinator = combinator.to('cuda')
            multi_modal_normalizer = multi_modal_normalizer.to('cuda')
            for s, m in models_dict.items():
                models_dict[s] = m.to('cuda')
            for s, m in single_modal_combinator.items():
                single_modal_combinator[s] = m.to('cuda')

        if self.args.distributed:
            for s, m in models_dict.items():
                m = utils.distributed.convert_to_sync_batch_norm(m)
                local_rank = int(os.environ["LOCAL_RANK"])
                models_dict[s] = torch.nn.parallel.DistributedDataParallel(m, device_ids=[local_rank],
                                                                           output_device=local_rank,
                                                                           find_unused_parameters=True)

        print(f'============= fold {fold_number} =====================')
        print('train dataset: ', repr(train_loader.dataset))
        if test_loader is not None:
            print('test dataset: ', repr(test_loader.dataset if isinstance(test_loader, dgl.dataloading.GraphDataLoader) else test_loader))
        for k, v in heldout_loaders.items():
            print(f'heldout dataset {k}: {repr(v.dataset if isinstance(v, dgl.dataloading.GraphDataLoader) else v)}')

        if self.args.distributed:
            train_loader.set_epoch(0)

        best_c_index = 0
        metric_logger = utils.utils.MetricLogger(delimiter="  ")
        iterator = iter(train_loader)
        for i in metric_logger.log_every(range(self.args.iteration), 10):

            torch.cuda.empty_cache()
            if self.args.distributed and i % len(train_loader) == 0:
                train_loader.set_epoch(int(i // len(train_loader)))

            # measure time
            t = time_os.time()

            try:
                data = next(iterator)
            except NameError:
                iterator = iter(train_loader)
                data = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                data = next(iterator)

            # collate the lazy graph
            if self.args.enable_lazy_graph:
                data = lazy_graph.collate_fn(data, self.args.modalities, patch_feature_extractor, self.args.cell_feature_batch_size)

            # measure time
            data_load_time = time_os.time() - t
            t = time_os.time()

            for s, m in models_dict.items():
                models_dict[s] = m.train()
                single_modal_combinator[s] = single_modal_combinator[s].train()
            multi_modal_normalizer = multi_modal_normalizer.train()
            combinator = combinator.train()

            # input('test2')
            # gather patient level info
            study_ids = data[self.args.modalities[0]][-1]
            mapper = {s.item(): i for i, s in enumerate(torch.unique(study_ids))}
            mapper_fn = lambda x: torch.Tensor([mapper[m.item()] for m in x]).to(x.device)

            _, censor, partial, survtime, interval, cls_field, study_ids = data[self.args.modalities[0]]
            study_ids_reindex = mapper_fn(study_ids)
            multi_modal_survtime = models.utils.aggregate_with_index(survtime, study_ids_reindex, len(mapper))
            multi_modal_interval = models.utils.aggregate_with_index(interval, study_ids_reindex, len(mapper)).type(
                torch.LongTensor)
            multi_modal_censor = models.utils.aggregate_with_index(censor, study_ids_reindex, len(mapper)).type(
                torch.BoolTensor)
            multi_modal_partial = models.utils.aggregate_with_index(partial, study_ids_reindex, len(mapper)).type(
                torch.BoolTensor)
            multi_modal_cls_field = models.utils.aggregate_with_index(cls_field, study_ids_reindex, len(mapper)).type(torch.LongTensor) if cls_field is not None else None

            multi_modal_embedding = torch.empty(0)
            if self.args.cuda:
                torch.cuda.empty_cache()
                device = torch.device('cuda')
                multi_modal_survtime = multi_modal_survtime.to(device)
                multi_modal_interval = multi_modal_interval.to(device)
                multi_modal_censor = multi_modal_censor.to(device)
                multi_modal_partial = multi_modal_partial.to(device)
                multi_modal_embedding = multi_modal_embedding.to(device)
                multi_modal_cls_field = multi_modal_cls_field.to(device) if multi_modal_cls_field is not None else None

            # input('test3')
            with autocast(device_type, enabled=amp_enabled, dtype=self.args.amp_type):

                # input('test4')
                multi_stage_loss = 0
                for s in self.args.modalities:
                    model = models_dict[s]
                    graph, censor, partial, survtime, interval, cls_field, study_ids = data[s]

                    # input('test5')
                    # convert study ids to sequential numbers
                    study_ids = mapper_fn(study_ids)

                    print('graph size ', graph.num_nodes(), graph.num_edges(), flush=True)
                    if self.args.cuda:
                        torch.cuda.empty_cache()
                        device = torch.device('cuda')
                        graph, censor, partial, survtime, interval, cls_field, study_ids = (graph.to(device), censor.to(device),
                                                                                            partial.to(device), survtime.to(device),
                                                                                            interval.to(device), cls_field.to(device) if cls_field is not None else None,
                                                                                            study_ids.to(device))

                    # measure time
                    data_prepration_time = time_os.time() - t
                    t = time_os.time()

                    embedding, single_embedding_pred, _ = model(graph)

                    # measure time
                    forward_time = time_os.time() - t
                    t = time_os.time()

                    if self.args.multi_stage_loss:
                        multi_stage_loss += models.loss.cox_loss(survtime, censor, partial,
                                                                single_embedding_pred, decoupling=self.args.dcl)
                    # aggregate embeddings
                    # Note: this aggregator ensures the alignment of patients within different slide types
                    output = single_modal_combinator[s](embedding, study_ids)
                    multi_modal_embedding = torch.cat((multi_modal_embedding, output.unsqueeze(1)), dim=1)


                multi_modal_embedding = multi_modal_normalizer(multi_modal_embedding)
                pred = combinator(multi_modal_embedding, temp=self.temp[i])

                # measure time
                multi_modal_time = time_os.time() - t
                t = time_os.time()


                if self.args.task == 'survival':
                    if self.args.interval_loss == 'chen':
                        loss = models.loss.nll_loss(pred, S=None, Y=multi_modal_interval, c=multi_modal_censor)
                        pred = -torch.sum(torch.cumprod(1 - pred, dim=1), dim=1)
                    elif self.args.interval_loss == 'hierarchical' or self.args.interval_loss == 'double hierarchical':
                        loss = models.loss.cox_loss(multi_modal_survtime, multi_modal_censor, multi_modal_partial, pred[0],
                                                    decoupling=self.args.dcl)
                        loss += torch.nn.functional.cross_entropy(pred[1], multi_modal_interval)
                        pred = pred[0]
                    else:
                        loss = models.loss.cox_loss(multi_modal_survtime, multi_modal_censor, multi_modal_partial, pred,
                                                    decoupling=self.args.dcl)
                elif self.args.task == 'classification':
                    if self.args.interval_loss == 'cross_entropy':
                        loss = torch.nn.functional.cross_entropy(pred, multi_modal_cls_field)
                        pred = pred.argmax(dim=1)
                    elif self.args.interval_loss == 'balanced_cross_entropy':
                        loss = torch.nn.functional.cross_entropy(pred, multi_modal_cls_field, weight=train_loader.dataset.cls_weights().to(pred.device))
                        pred = pred.argmax(dim=1)
                    elif self.args.interval_loss == 'balanced_hinge':
                        loss = torch.nn.functional.multi_margin_loss(pred, multi_modal_cls_field, weight=train_loader.dataset.cls_weights().to(pred.device), margin=0.8)
                        pred = pred.argmax(dim=1)

            loss = loss + self.args.multi_stage_loss * multi_stage_loss
            loss = loss / self.args.gradient_accumulation

            # measure time
            loss_time = time_os.time() - t
            t = time_os.time()

            if self.args.amp_type == torch.float16:
                # Backprop w/ gradient scaling
                self.backward(GradScaler(), loss, optimizer)
            else:
                loss.backward()

            if i % self.args.gradient_accumulation == 0 or i == self.args.iteration - 1:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if self.args.cuda:
                torch.cuda.synchronize()

            # measure time
            optim_time = time_os.time() - t
            t = time_os.time()

            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]['lr'])
            metric_logger.update(weight_decay=optimizer.param_groups[0]['weight_decay'])

            pred = pred.detach().cpu().numpy().reshape(-1)
            multi_modal_censor = multi_modal_censor.detach().cpu().numpy().reshape(-1)
            multi_modal_survtime = multi_modal_survtime.detach().cpu().numpy().reshape(-1)
            multi_modal_cls_field = multi_modal_cls_field.detach().cpu().numpy().reshape(-1) if multi_modal_cls_field is not None else None

            self.monitoring.log({
                'train/loss': loss.item(),
                'train/cindex': utils.utils.c_index_score(pred, multi_modal_censor, multi_modal_survtime),
                'train/cls_acc': utils.utils.accuracy(pred, multi_modal_cls_field) if multi_modal_cls_field is not None else None,
                'train/cls_bacc': utils.utils.balanced_accuracy(pred, multi_modal_cls_field) if multi_modal_cls_field is not None else None,
                'train/pvalue': utils.utils.cox_log_rank(pred, multi_modal_censor, multi_modal_survtime),
                'train/accuracy': utils.utils.accuracy_cox(pred, multi_modal_censor),
                'train/lr': optimizer.param_groups[0]['lr'],
            }, step=i)

            # measure time
            log_time = time_os.time() - t
            t = time_os.time()


            metric_logger.update(data_load_time=data_load_time, 
                                 data_prepration_time=data_prepration_time,
                                 forward_time=forward_time, 
                                 multi_modal_time=multi_modal_time,
                                 loss_time=loss_time, 
                                 optim_time=optim_time,
                                 log_time=log_time)
            
            print(f'validate iteration {i}', flush=True)
            epoch = i // len(train_loader)
            if self.args.validation_interval != 0 and (
                (i % self.args.validation_interval == 0) or (i == self.args.iteration - 1)): #(i % len(train_loader) == len(train_loader) - 1)):

                # delete the train iterator to free up memory and wait for the workers to finish
                del iterator
                time_os.sleep(5)


                with torch.no_grad():
                    validation_metrics = self._validate(models_dict, combinator, multi_modal_normalizer, single_modal_combinator, test_loader)
                    heldout_metrics = {k: self._validate(models_dict, combinator, multi_modal_normalizer, single_modal_combinator, v) for k, v in heldout_loaders.items()}

                if validation_metrics is not None and validation_metrics['cindex'] > best_c_index:
                    self._save(models_dict, combinator, single_modal_combinator, multi_modal_normalizer, optimizer)

                for metric, value in validation_metrics.items():
                    if metric == 'df':
                        continue
                    prefix = "metric/"
                    if self.args.fold_number is None:
                        prefix += f"{fold_number}/"
                    # iteration based metrics
                    if i % self.args.validation_interval == 0:
                        self.monitoring.log({f"{prefix}{metric}": value, 'iteration': i, 'epoch': epoch}, step=i)
                    # epoch based metrics
                    if i % len(train_loader) == len(train_loader) - 1:
                        self.monitoring.log({f"epoch_{prefix}{metric}": value, 'iteration': i, 'epoch': epoch}, step=i)
                # save predictions for each iteration
                if i % self.args.validation_interval == 0 and validation_metrics is not None:
                    self.monitoring.save_df(validation_metrics['df'], key=f"prediction_iteration_{i}", step=i)
                    for k, v in heldout_metrics.items():
                        self.monitoring.save_df(v['df'], key=f"heldout/{k}_prediction_iteration_{i}", step=i)
                if i % len(train_loader) == len(train_loader) - 1 and validation_metrics is not None:
                    self.monitoring.save_df(validation_metrics['df'], key=f"prediction_{i // len(train_loader)}", step=i)
                    for k, v in heldout_metrics.items():
                        self.monitoring.save_df(v['df'], key=f"heldout/{k}_prediction_{i // len(train_loader)}", step=i)
                if validation_metrics is not None:
                    print('validation metrics: {}'.format({k: v for k, v in validation_metrics.items() if k != 'df'}))

                # measure validation time
                metric_logger.update(validation_time=time_os.time() - t)

        metric_logger.synchronize_between_processes()
        with torch.no_grad():
            try:
                del train_loader, iterator
            except:
                pass
            time_os.sleep(5)
            print(f"Averaged stats for fold {fold_number}: {metric_logger}")
            print('validate after test set', flush=True)
            if utils.distributed.get_rank() == 0:
                metric = self._validate(models_dict, combinator, multi_modal_normalizer, single_modal_combinator, test_loader)
                # del test_loader
                time_os.sleep(30)
                csv_name = os.path.join(self.args.save_dir, f"prediction_{fold_number}.csv")
                if metric is not None:
                    metric['df'].to_csv(csv_name, index=False)
                    self.monitoring.save_df(metric['df'])

                print('validate after heldout set', flush=True)
                for k, v in heldout_loaders.items():
                    time_os.sleep(30)
                    m = self._validate(models_dict, combinator, multi_modal_normalizer, single_modal_combinator, v)
                    self.monitoring.save_df(m['df'], key=f"heldout/{k}_prediction_last")
                    # del v

            if utils.distributed.get_rank() == 0:
                self._save(models_dict, combinator, single_modal_combinator, multi_modal_normalizer, optimizer)
                return metric
            else:
                return {}

    def _validate(self, models_dict, combinator, multi_modal_normalizer, single_modal_combinator, test_loader):

        if FAST_VALIDATION:
            return self._fast_validate(models_dict, combinator, multi_modal_normalizer, single_modal_combinator, test_loader)

        # start time
        start_time = time_os.time()

        if test_loader is None:
            return None
        for s, m in models_dict.items():
            models_dict[s] = m.eval()
            single_modal_combinator[s] = single_modal_combinator[s].eval()
        multi_modal_normalizer = multi_modal_normalizer.eval()
        combinator = combinator.eval()

        conf_pred_all, risk_pred_all, censor_all, partial_all, survtime_all, study_id_all, cls_all, loss_list = (
            [], np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), []
        )

        total_flops = 0
        total_patient_count = 0

        for data in test_loader:

            # collate the lazy graph
            if self.args.enable_lazy_graph:
                data = lazy_graph.collate_fn(data, self.args.modalities, patch_feature_extractor, self.args.cell_feature_batch_size)

            # gather patient level info
            study_ids = data[self.args.modalities[0]][-1]
            mapper = {s.item(): i for i, s in enumerate(torch.unique(study_ids))}
            mapper_fn = lambda x: torch.Tensor([mapper[m.item()] for m in x]).to(x.device)

            _, censor, partial, survtime, interval, cls_field, study_ids = data[self.args.modalities[0]]
            study_ids_reindex = mapper_fn(study_ids)
            multi_modal_survtime = models.utils.aggregate_with_index(survtime, study_ids_reindex, len(mapper))
            multi_modal_interval = models.utils.aggregate_with_index(interval, study_ids_reindex, len(mapper)).type(
                torch.LongTensor)
            multi_modal_censor = models.utils.aggregate_with_index(censor, study_ids_reindex, len(mapper)).type(
                torch.BoolTensor)
            multi_modal_partial = models.utils.aggregate_with_index(partial, study_ids_reindex, len(mapper)).type(
                torch.BoolTensor)
            multi_modal_study_id = models.utils.aggregate_with_index(study_ids, study_ids_reindex, len(mapper))
            multi_modal_cls_field = models.utils.aggregate_with_index(cls_field, study_ids_reindex, len(mapper)).type(torch.LongTensor) if cls_field is not None else None

            multi_modal_embedding = torch.empty(0)
            if self.args.cuda:
                device = torch.device('cuda')
                multi_modal_survtime = multi_modal_survtime.to(device)
                multi_modal_interval = multi_modal_interval.to(device)
                multi_modal_censor = multi_modal_censor.to(device)
                multi_modal_partial = multi_modal_partial.to(device)
                multi_modal_study_id = multi_modal_study_id.to(device)
                multi_modal_embedding = multi_modal_embedding.to(device)
                multi_modal_cls_field = multi_modal_cls_field.to(device) if multi_modal_cls_field is not None else None

            for s in self.args.modalities:
                model = models_dict[s]
                graph, censor, partial, survtime, interval, cls_field, study_ids = data[s]
                study_ids = mapper_fn(study_ids)

                if self.args.cuda:
                    device = torch.device('cuda')
                    graph, censor, partial, survtime, interval, cls_field = graph.to(device), censor.to(device), partial.to(
                        device), survtime.to(device), interval.to(device), cls_field.to(device) if cls_field is not None else None
                # print('evaluation graph ', graph.num_nodes(), graph.num_edges(), flush=True)

                embedding = []
                unbatched = dgl.unbatch(graph.to('cpu'))
                size = 10
                for i in range(0, len(unbatched), size):
                    embedding_m, _, _ = model(dgl.batch(unbatched[i:min(i+size, len(unbatched))]).to(device))
#                    print('g', g.num_nodes(), g.num_edges(), flush=True)
                    embedding.append(embedding_m)
                embedding = torch.cat(embedding, dim=0)
#                total_flops += FlopCountAnalysis(model, graph).total()

                # Note: this aggregator ensures the alignment of patients within different slide types
                output = single_modal_combinator[s](embedding, study_ids)
#                total_flops += FlopCountAnalysis(single_modal_combinator[s], (embedding, study_ids)).total()
                multi_modal_embedding = torch.cat((multi_modal_embedding, output.unsqueeze(1)), dim=1)

            multi_modal_embedding = multi_modal_normalizer(multi_modal_embedding)
            pred = combinator(multi_modal_embedding)
#            total_flops += FlopCountAnalysis(combinator, multi_modal_embedding).total()

            original_pred = pred.detach().cpu().numpy()
            if self.args.task == 'survival':
                if self.args.interval_loss == 'chen':
                    loss = models.loss.nll_loss(pred, S=None, Y=multi_modal_interval, c=multi_modal_censor)
                    pred = -torch.sum(torch.cumprod(1 - pred, dim=1), dim=1)
                elif self.args.interval_loss == 'hierarchical' or self.args.interval_loss == 'double hierarchical':
                    loss = models.loss.cox_loss(multi_modal_survtime, multi_modal_censor, multi_modal_partial, pred[0],
                                                decoupling=self.args.dcl)
                    loss += torch.nn.functional.cross_entropy(pred[1], multi_modal_interval)
                    pred = pred[0]
                else:
                    loss = models.loss.cox_loss(multi_modal_survtime, multi_modal_censor, multi_modal_partial, pred,
                                                decoupling=self.args.dcl)
            elif self.args.task == 'classification':
                if self.args.interval_loss == 'cross_entropy':
                    loss = torch.nn.functional.cross_entropy(pred, multi_modal_cls_field)
                    pred = pred.argmax(dim=1)
                elif self.args.interval_loss == 'balanced_cross_entropy':
                    loss = torch.nn.functional.cross_entropy(pred, multi_modal_cls_field, weight=torch.tensor([1.0, 2.0]).to(pred.device)) # NOTE: the weight doesn't matter here
                    pred = pred.argmax(dim=1)
                elif self.args.interval_loss == 'balanced_hinge':
                    loss = torch.nn.functional.multi_margin_loss(pred, multi_modal_cls_field, weight=torch.tensor([1.0, 2.0]).to(pred.device), margin=0.8)
                    pred = pred.argmax(dim=1)

            loss_list.append(loss.item())

            conf_pred_all.append(original_pred.reshape(1, -1).tolist())
            risk_pred_all = np.concatenate((risk_pred_all, pred.detach().cpu().numpy().reshape(-1)))
            censor_all = np.concatenate((censor_all, multi_modal_censor.detach().cpu().numpy().reshape(-1)))
            partial_all = np.concatenate((partial_all, multi_modal_partial.detach().cpu().numpy().reshape(-1)))
            survtime_all = np.concatenate((survtime_all, multi_modal_survtime.detach().cpu().numpy().reshape(-1)))
            study_id_all = np.concatenate((study_id_all, multi_modal_study_id.detach().cpu().numpy().reshape(-1)))
            cls_all = np.concatenate((cls_all, multi_modal_cls_field.detach().cpu().numpy().reshape(-1))) if multi_modal_cls_field is not None else None

            total_patient_count += multi_modal_study_id.size(0)

        risk_pred_all, censor_all, partial_all, survtime_all, df = utils.utils.hazard_average_by_patient(risk_pred_all,
                                                                                                        censor_all,
                                                                                                        partial_all,
                                                                                                        survtime_all,
                                                                                                        study_id_all,
                                                                                                        drop_partial=True)
        df['confidence_prediction'] = conf_pred_all

        cindex_test = utils.utils.c_index_score(risk_pred_all, censor_all, survtime_all)
        accuracy_test = utils.utils.accuracy(risk_pred_all, cls_all)
        balanced_accuracy_test = utils.utils.balanced_accuracy(risk_pred_all, cls_all)
        pvalue_test = utils.utils.cox_log_rank(risk_pred_all, censor_all, survtime_all)
        surv_acc_test = utils.utils.accuracy_cox(risk_pred_all, censor_all)

        print('validation time', time_os.time() - start_time, flush=True)

        return {'cindex': cindex_test, 'pvalue': pvalue_test, 'survival acc': surv_acc_test,
                'cox loss': sum(loss_list) / len(loss_list), 'test size': len(risk_pred_all), 'df': df,
                'avg flop patient': total_flops / total_patient_count, 'cls_accuracy': accuracy_test, 
                'cls_balanced_accuracy': balanced_accuracy_test, 'loss': sum(loss_list) / len(loss_list)}


    @torch.inference_mode()
    def _fast_validate(self, models_dict, combinator, multi_modal_normalizer, single_modal_combinator, test_loader):

        # start time
        start_time = time_os.time()

        if test_loader is None:
            return None
        
        model = models_dict['he']

        model = model.eval()
        single_modal_combinator = single_modal_combinator['he'].eval()
        multi_modal_normalizer = multi_modal_normalizer.eval()
        combinator = combinator.eval()

        conf_pred_all, risk_pred_all, censor_all, partial_all, survtime_all, study_id_all, cls_all, loss_list = (
            [], np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), []
        )

        total_flops = 0
        total_patient_count = 0

        for inner_dataset in test_loader:

            def inner_collate(batch):
                graph = dgl.batch([g for g, _, _, _, _, _, _ in batch])
                return (graph,) + tuple(batch[0][1:])
            inner_dataloader = dgl.dataloading.GraphDataLoader(inner_dataset, batch_size=60, drop_last=False, shuffle=False, num_workers=3, collate_fn=inner_collate)

            embedding = []
            t = time_os.time()
            for graph, censor, partial, survtime, interval, cls_field, study_id in inner_dataloader:
                print('load time', time_os.time() - t, flush=True)
                if self.args.cuda:
                    device = torch.device('cuda')
                    graph = graph.to(device)
                    cls_field = cls_field.to(device) if cls_field is not None else None
                t = time_os.time()
                embedding_m, _, _ = model(graph)
                print('time', time_os.time() - t, flush=True)
                t = time_os.time()
                embedding.append(embedding_m)
            embedding = torch.cat(embedding, dim=0)

            multi_modal_embedding = single_modal_combinator(embedding, torch.zeros(embedding.size(0)).to(embedding.device))
            multi_modal_normalizer(multi_modal_embedding.unsqueeze(1))
            pred = combinator(multi_modal_embedding)

            original_pred = pred.detach().cpu().numpy()
            if self.args.task == 'survival':
                if self.args.interval_loss == 'chen':
                    loss = models.loss.nll_loss(pred, S=None, Y=interval, c=censor)
                    pred = -torch.sum(torch.cumprod(1 - pred, dim=1), dim=1)
                elif self.args.interval_loss == 'hierarchical' or self.args.interval_loss == 'double hierarchical':
                    loss = models.loss.cox_loss(survtime, censor, partial, pred[0], decoupling=self.args.dcl)
                    loss += torch.nn.functional.cross_entropy(pred[1], interval)
                    pred = pred[0]
                else:
                    loss = models.loss.cox_loss(survtime, censor, partial, pred, decoupling=self.args.dcl)
            elif self.args.task == 'classification':
                if self.args.interval_loss == 'cross_entropy':
                    loss = torch.nn.functional.cross_entropy(pred, cls_field)
                    pred = pred.argmax(dim=1)
                elif self.args.interval_loss == 'balanced_cross_entropy':
                    loss = torch.nn.functional.cross_entropy(pred, cls_field, weight=torch.tensor([1.0, 2.0]).to(pred.device)) # NOTE: the weight doesn't matter here
                    pred = pred.argmax(dim=1)
                elif self.args.interval_loss == 'balanced_hinge':
                    loss = torch.nn.functional.multi_margin_loss(pred, cls_field, weight=torch.tensor([1.0, 2.0]).to(pred.device), margin=0.8)
                    pred = pred.argmax(dim=1)

            loss_list.append(loss.item())

            conf_pred_all.append(original_pred.reshape(1, -1).tolist())
            risk_pred_all = np.concatenate((risk_pred_all, pred.detach().cpu().numpy().reshape(-1)))
            censor_all = np.concatenate((censor_all, censor.detach().cpu().numpy().reshape(-1)))
            partial_all = np.concatenate((partial_all, partial.detach().cpu().numpy().reshape(-1)))
            survtime_all = np.concatenate((survtime_all, survtime.detach().cpu().numpy().reshape(-1)))
            study_id_all = np.concatenate((study_id_all, study_id.detach().cpu().numpy().reshape(-1)))
            cls_all = np.concatenate((cls_all, cls_field.detach().cpu().numpy().reshape(-1))) if cls_field is not None else None

            total_patient_count += 1

        risk_pred_all, censor_all, partial_all, survtime_all, df = utils.utils.hazard_average_by_patient(risk_pred_all,
                                                                                                        censor_all,
                                                                                                        partial_all,
                                                                                                        survtime_all,
                                                                                                        study_id_all,
                                                                                                        drop_partial=True)
        df['confidence_prediction'] = conf_pred_all

        cindex_test = utils.utils.c_index_score(risk_pred_all, censor_all, survtime_all)
        accuracy_test = utils.utils.accuracy(risk_pred_all, cls_all)
        balanced_accuracy_test = utils.utils.balanced_accuracy(risk_pred_all, cls_all)
        pvalue_test = utils.utils.cox_log_rank(risk_pred_all, censor_all, survtime_all)
        surv_acc_test = utils.utils.accuracy_cox(risk_pred_all, censor_all)

        print('validation time', time_os.time() - start_time, flush=True)

        return {'cindex': cindex_test, 'pvalue': pvalue_test, 'survival acc': surv_acc_test,
                'cox loss': sum(loss_list) / len(loss_list), 'test size': len(risk_pred_all), 'df': df,
                'avg flop patient': 0, 'cls_accuracy': accuracy_test, 
                'cls_balanced_accuracy': balanced_accuracy_test, 'loss': sum(loss_list) / len(loss_list)}


    def _save(self, models_dict, combinator, single_modal_combinator, multi_modal_normalizer, optimizer):
        models_dict = copy.deepcopy(models_dict)
        for s, m in models_dict.items():
            if isinstance(m, torch.nn.parallel.DistributedDataParallel):
                models_dict[s] = m
        torch.save({
            "model_dict": {s: m.state_dict() for s, m in models_dict.items()},
            "combinator": combinator.state_dict(),
            "multi_modal_normalizer": multi_modal_normalizer.state_dict(),
            "single_modal_combinator": single_modal_combinator.state_dict(),
            "optim": optimizer.state_dict(),
        },
            os.path.join(self.args.save_dir, f"final_model.pt"))

    def _set_optimizer(self, params):
        self.args.lr = self.args.lr * (self.args.batch_size * utils.distributed.get_world_size()) / 256.
        if self.args.optim == 'adam':
            return torch.optim.Adam(params, lr=self.args.lr, betas=(0.9, 0.99), weight_decay=self.args.weight_decay)
        if self.args.optim == 'adamw':
            return torch.optim.AdamW(params, lr=self.args.lr, betas=(0.9, 0.99), weight_decay=self.args.weight_decay)
        if self.args.optim == 'sgd':
            return torch.optim.SGD(params, lr=self.args.lr, momentum=0.9, weight_decay=self.args.weight_decay)
        else:
            raise RuntimeError(f'invalid optimizer type {self.args.optim}')

    def _set_scheduler(self, optimizer):
        if self.args.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.args.iteration)
        else:
            raise RuntimeError(f'invalid scheduler type {self.args.scheduler}')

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

    def _create_single_modal_combinator(self):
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

    def _create_multi_stage_model(self):
        pass

    def _create_combinator(self, in_features):
        if self.args.combinator_type == 'simple':
            return models.multi_modal_combinator.SimpleCombinator(mode_in_features=in_features,
                                                                  mode_count=len(self.args.modalities),
                                                                  weight_sharing=self.args.combinator_weight_sharing,
                                                                  interval_type=self.args.interval_loss,
                                                                  bin_count=self.args.bin_count if self.args.task == 'survival' else self.args.n_classes)
        elif self.args.combinator_type == 'attention':
            return models.multi_modal_combinator.ModalityAttentionCombinator(mode_in_features=in_features,
                                                                             weight_sharing=self.args.combinator_weight_sharing,
                                                                             interval_type=self.args.interval_loss,
                                                                             bin_count=self.args.bin_count if self.args.task == 'survival' else self.args.n_classes)
        elif self.args.combinator_type == 'transformer':
            return models.multi_modal_combinator.TransformerCombinator(mode_in_features=in_features,
                                                                       weight_sharing=self.args.combinator_weight_sharing,
                                                                       cls_token=self.args.transformer_cls_token,
                                                                       pool=self.args.transformer_pool,
                                                                       n_head=self.args.transformer_n_head,
                                                                       interval_type=self.args.interval_loss,
                                                                       bin_count=self.args.bin_count if self.args.task == 'survival' else self.args.n_classes)
        raise RuntimeError('Combinator type was not expected')

    def _create_norm_layer(self, norm_type, n_feat):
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

    def parse_args(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--data_dir', default='./data', type=str, help="dataset path")
        parser.add_argument('--cuda', default=True, type=utils.utils.bool_flag, help='use cuda')
        parser.add_argument('--save_dir', default='./checkpoint', type=str, help='checkpoint path')
        parser.add_argument('--seed', default=0, type=int, help='random seed')
        parser.add_argument('--job_name', default="", type=str, help='job name')
        parser.add_argument('--slurm_job_id', default="", type=str, help='slurm job id')
        parser.add_argument('--optim', default='adam', type=str.lower, help='optimizer name')
        parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
        parser.add_argument('--weight_decay', default=0.0004, type=float, help='weight decay')
        parser.add_argument('--scheduler', default='cosine', type=str.lower, help='scheduler type')
        parser.add_argument('--iteration', default=30000, type=int, help='iterations')
        parser.add_argument('--fold', default=5, type=int, help='number of cross-validation folds')
        parser.add_argument('--fold_number', default=utils.utils.nullable_int_flag, type=int,
                            help='fold number to run (None means all the folds)')
        parser.add_argument('--batch_size', default=512, type=int, help='batch size')
        parser.add_argument('--validation_interval', default=1000, type=int, help='validation interation')
        parser.add_argument('--worker_count', default=0, type=int, help='number of workers')
        parser.add_argument('--hetero_type_count', default=None, type=utils.utils.nullable_int_flag,
                            help='number of node types for heterogeneous graph')
        parser.add_argument('--cache', default=True, type=utils.utils.bool_flag, help='use dataset cache')
        parser.add_argument('--arch', default=None, type=str.lower, help='pathomic | simple')
        parser.add_argument('--input_dim', default=None, type=int, help='input dimension of the graph')
        parser.add_argument('--neptune', default=True, type=utils.utils.bool_flag, help='monitor with neptune')
        parser.add_argument('--wandb', default=True, type=utils.utils.bool_flag, help='monitor with wandb')
        parser.add_argument('--weight_sharing', default=False, type=utils.utils.bool_flag,
                            help='use weight sharing in model')
        parser.add_argument('--multi_modal_weight_sharing', default=False, type=utils.utils.bool_flag,
                            help='use weight sharing across modalities')
        parser.add_argument('--distributed', default=False, type=utils.utils.bool_flag, help='use multi-gpu training')
        parser.add_argument('--tags', nargs='+', default=None, help='monitoring tags')
        parser.add_argument('--dataset_unique_name', type=str, default=None, help='dataset unique name')
        parser.add_argument('--dataset_save_dir', type=str, default=None, help='directory save dir')
        parser.add_argument('--modalities', nargs='+', default=None, help='modality names')
        parser.add_argument('--combinator_weight_sharing', default=False, type=utils.utils.bool_flag,
                            help='use weight sharing for the combinator')
        parser.add_argument('--single_combinator_weight_sharing', default=False, type=utils.utils.bool_flag,
                            help='use weight sharing for the combinator')
        parser.add_argument('--combinator_type', default='simple', type=str.lower,
                            help='combinator type to use for modality combination')
        parser.add_argument('--transformer_cls_token', default=False, type=utils.utils.bool_flag,
                            help='use cls token in transformer')
        parser.add_argument('--transformer_pool', default='mean', type=str.lower,
                            help='transformer pooling type')
        parser.add_argument('--transformer_n_head', default=1, type=int,
                            help='transformer number of attention heads')
        parser.add_argument('--transformer_pos', default=False, type=utils.utils.bool_flag,
                            help='use position encoding in transformer')
        parser.add_argument('--single_modal_combinator_type', default='simple', type=str,
                            help='combinator mode for single modal aggregation')
        parser.add_argument('--subtypes', nargs='+', default=None, help='subtypes')
        parser.add_argument('--edge_weighting', type=utils.utils.nullable_str_flag, default=False, help='use edge information: similarity or distance')
        parser.add_argument('--conv_type', default='sage', type=str.lower, help='type of convolution')
        parser.add_argument('--distance_feature', default=False, type=utils.utils.bool_flag, help='distance features')
        parser.add_argument('--batch_censor_portion', default=None, type=utils.utils.nullable_float_flag,
                            help='portion of censor cases in a batch')
        parser.add_argument('--dcl', default=False, type=utils.utils.bool_flag, help='use decouple contrastive loss')
        parser.add_argument('--multi_stage_loss', default=0, type=float, help='multi stage loss factor')
        parser.add_argument('--auto_gpu', default=False, type=utils.utils.bool_flag, help='select gpus automatically')
        parser.add_argument('--interval_loss', default=None, type=utils.utils.nullable_str_flag,
                            help='interval loss type: chen, hierarchical, confidence, none')
        parser.add_argument('--bin_count', default=4, type=int, help='number of interval bin count')
        parser.add_argument('--learnable_skip_connection', default=False, type=utils.utils.bool_flag,
                            help='use learnable_skip_connection')
        parser.add_argument('--temprature', default=False, type=utils.utils.bool_flag, help='use temprature')
        parser.add_argument('--node_drop', default=None, type=utils.utils.nullable_float_flag,
                            help='probablity of node drop')
        parser.add_argument('--train_only_transform', default=False, type=utils.utils.bool_flag,
                            help='use transform in train only')
        parser.add_argument('--multi_mode_norm', default=None, type=utils.utils.nullable_str_flag,
                            help='normalization for single mode: none, batch, layer, instance')
        parser.add_argument('--mid_relu', default=False, type=utils.utils.bool_flag, help='enable mid relu')
        parser.add_argument('--dataset_name', default="tumorbank", type=str.lower, help='dataset name')
        parser.add_argument('--rotation_aug', default=False, type=utils.utils.bool_flag, help='enable rotation_aug')
        parser.add_argument('--position_encoding', default=None, type=utils.utils.nullable_str_flag, help='position_encoding for point cloud. options: none, concat, randla')
        parser.add_argument('--preconv', default=False, type=utils.utils.bool_flag, help='enable preconv')
        parser.add_argument('--dynamic_graph', default=None, type=utils.utils.nullable_int_flag, help='dynamic graph knn')
        parser.add_argument('--dynamic_graph_expansion_scale', default=0, type=float, help='dynamic graph knn expansion scale')
        parser.add_argument('--expansion_pos_encoding', default=False, type=utils.utils.bool_flag, help='expansion pos encoding')
        parser.add_argument('--pair_norm', default=False, type=utils.utils.bool_flag, help='enable pair normalization')
        parser.add_argument('--pooling_type', default='sag', type=utils.utils.nullable_str_flag, help='pooling type')
        parser.add_argument('--pooling_ratio', default=0.2, type=float, help='pooling ratio')
        parser.add_argument('--layer_sharing', default=False, type=utils.utils.bool_flag, help='layer sharing')
        parser.add_argument('--gated_attention', default='', type=utils.utils.nullable_str_flag, help='enable gated attention: mean, var{n_head}')
        parser.add_argument('--intra_sharing', default=False, type=utils.utils.bool_flag, help='enable intra_sharing')
        parser.add_argument('--heldout', default=False, type=utils.utils.bool_flag, help='enable heldout')
        parser.add_argument('--extra_layer', default=False, type=utils.utils.bool_flag, help='enable extra_layer')
        parser.add_argument('--expansion_dim_factor', default=2, type=float, help='expansion_dim_factor')
        parser.add_argument('--plot_graph', default=False, type=utils.utils.bool_flag, help='plot graph')
        parser.add_argument('--similarity_encoding', default=False, type=utils.utils.bool_flag, help='similarity encoding')
        parser.add_argument('--hierarchical_attention', default=False, type=utils.utils.bool_flag, help='hierarchical_attention')
        parser.add_argument('--n_layers', default=3, type=int, help='num gnn layers')
        parser.add_argument('--fully_connected', default=False, type=utils.utils.bool_flag, help='fully connected')
        parser.add_argument('--nhid', default=256, type=int, help='hidden dim of gnn')
        parser.add_argument('--graph_dim', default=128, type=int, help='output dim of gnn')
        parser.add_argument('--multi_block', default=0, type=int, help='shared block length')
        parser.add_argument('--gradient_accumulation', default=1, type=int, help='gradient accumulation')
        parser.add_argument('--single_layer_preconv', default=False, type=utils.utils.bool_flag, help='single_layer_preconv')
        parser.add_argument('--mutual_waterfall', default=False, type=utils.utils.bool_flag, help='mutual attetnion waterfall')
        parser.add_argument('--instance_drop', default=None, type=utils.utils.nullable_float_flag, help='ratio for the instance drop')
        parser.add_argument('--amp_type', default='fp32', type=str, help='mixed percision')
        parser.add_argument('--neighbor_sampling', default=False, type=utils.utils.bool_flag, help='use neighbor sampling')
        parser.add_argument('--fixed_cache_size', default=None, type=utils.utils.nullable_int_flag, help='cache size in bytes')
        parser.add_argument('--external_heldout', default=None, type=utils.utils.nullable_list_flag, help='external heldout')
        parser.add_argument('--task', default='survival', type=str.lower, help='task type: survival, classification')
        parser.add_argument('--classification_field', default=None, type=utils.utils.nullable_str_flag, help='classification field')
        parser.add_argument('--n_classes', default=None, type=utils.utils.nullable_int_flag, help='number of classes')
        parser.add_argument('--enable_lazy_graph', default=False, type=utils.utils.bool_flag, help='enable lazy graph')
        parser.add_argument('--lazy_slide_path', default=None, type=utils.utils.nullable_str_flag, help='lazy slide path')
        parser.add_argument('--cell_feature_batch_size', default=512, type=int, help='cell feature batch size')
        parser.add_argument('--trial_run', default=False, type=utils.utils.bool_flag, help='trial run')
        parser.add_argument('--test_batch_size', default=2, type=int, help='test batch size')
        parser.add_argument('--heldout_batch_size', default=2, type=int, help='heldout batch size')
        parser.add_argument('--test_worker_count', default=0, type=int, help='test workers')
        parser.add_argument('--heldout_worker_count', default=0, type=int, help='heldout workers')
        
        
        

        self.args = parser.parse_args()
        os.makedirs(self.args.save_dir, exist_ok=True)


        with open(os.path.join(self.args.save_dir, 'config.json'), 'w') as f:
            json.dump(vars(self.args), f)

        self.args.amp_type = utils.utils.amp_dtype_to_torch_dtype(self.args.amp_type)
