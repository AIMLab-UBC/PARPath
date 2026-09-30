import copy
import os
import random
import typing
import glob
import pickle

import dgl
import dgl.data.utils
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import time as time_os
import dataset
import utils.utils
from data_workflow.meta_data import meta_data, folding
from dataset.dataset import GraphDataset

DATA_SAVE_KEY = 'DATA'


class MultiModalGraphDataset(GraphDataset):

    def __init__(self, slide_types: str, **kwargs):
        self._slide_types = [s.lower() for s in set(slide_types)]
        super(MultiModalGraphDataset, self).__init__(**kwargs)
        self._cls_weights = None
        assert self._cache

    @property
    def slide_types(self):
        return self._slide_types

    def process(self):
        """
        Read graphs from the data path with their corresponding study IDs
        """
        self._outcome = pd.read_csv(os.path.join(self.raw_dir, dataset.const.OUTCOME_FILENAME))

        ############################################################################################
        disc_labels, q_bins = pd.qcut(self._outcome.loc[self._outcome.status != dataset.const.CENSORED_STATUS, 'time'],
                                      q=self._bin_count, retbins=True, labels=False)
        eps = 1e-6
        q_bins[-1] = self._outcome['time'].max() + eps
        q_bins[0] = self._outcome['time'].min() - eps

        disc_labels, q_bins = pd.cut(self._outcome['time'], bins=q_bins, retbins=True, labels=False, right=False, include_lowest=True)
        self._outcome['interval'] = disc_labels.values.astype(int)

        self._core_to_study_id = pd.read_csv(os.path.join(self.raw_dir, dataset.const.CORE_ID_FILENAME))
        self._invalid_study_ids = pd.read_csv(
            os.path.join(self.raw_dir, dataset.const.INVALID_STUDY_IDS_FILENAME)).study_id.values

        self.valid_files_list = None
        if os.path.exists(os.path.join(self.raw_dir, 'valid_cores.csv')):
            self.valid_files_list = pd.read_csv(os.path.join(self.raw_dir, 'valid_cores.csv'))
        
        graph_files = utils.utils.list_files(self.raw_dir, '.bin')

        unique_study_ids = []
        self._data_files = []
        self.file_name = [] # todo: needs to be implemented
        slide_count = 0
        for f in tqdm(graph_files, disable=not self.show_bar):
            for data, is_valid in self._read_record(f):
                if not is_valid:
                    continue
                if self._distance_feature:
                    data = (utils.graph.concat_edge_distance_features(data[0]),) + data[1:]
                *_, study_id, slide_type = data
                if study_id not in unique_study_ids:
                    unique_study_ids.append(study_id)
                    self._data_files.append({s: [] for s in self._slide_types})
                    self.file_name.append({s: [] for s in self._slide_types})
                slide_count += 1
                study_id_index = unique_study_ids.index(study_id)
                self._data_files[study_id_index][slide_type].append(data[:len(data) - 1])
                self.file_name[study_id_index][slide_type].append(os.path.split(f)[1])
        # remove patients with empty modalities
        invalid_index = [i for i, patient in enumerate(self._data_files) for _, s_v in patient.items() if len(s_v) == 0]
        print('removed study ids: ', [unique_study_ids[i] for i in invalid_index])
        print('removed core ids: ',
              [self._core_to_study_id.loc[self._core_to_study_id.study_id == unique_study_ids[i]].core_id.values[0] for
               i in invalid_index])
        self._data_files = [d for i, d in enumerate(self._data_files) if i not in invalid_index]
        self.file_name = [d for i, d in enumerate(self.file_name) if i not in invalid_index]
        self._study_ids = [d[self._slide_types[0]][0][-1] for d in self._data_files]
        self._censor_status = [d[self._slide_types[0]][0][1] for d in self._data_files]

        print(f'>>>>>>>>>>>>>>>>>>>> {self.dataset_name} <<<<<<<<<<<<<<<')
        print(f'number of total slides', slide_count, flush=True)
        print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>><<<<<<<<<<<<<<<<<<<<<<<<<<<<')

    @staticmethod
    def _convert_name_to_type(name):
        name = os.path.split(os.path.splitext(name)[0])[1]
        name = name.split('_')[3].split('-')[0]
        return name.lower()

    def _read_record(self, record_path: str):

        slide_type = meta_data.filename_to_stain_name(record_path, self._dataset_name).lower()
        if slide_type not in self._slide_types:
            return None, False

        graph = dgl.load_graphs(record_path)

        # core_id = graph[1]['patient_id'].item()  # field name subject to change to "core_id"
        core_id = meta_data.filename_to_patient_id(record_path, self._dataset_name)
        study_id = self._core_to_study_id.loc[self._core_to_study_id.core_id == core_id]
        if study_id.shape[0] == 0:
            print('study id not found for core id: ', core_id, flush=True)
            return None, False
        assert study_id.shape[0] == 1, f"Multiple study ids found for core id: {core_id}"
        study_id = study_id.study_id.values[0]

        if study_id in self._invalid_study_ids:
            print('invalid study id: ', study_id, flush=True)
            return None, False

        patient_outcome = self._outcome.loc[self._outcome.study_id == study_id]
        if patient_outcome.shape[0] == 0:  # have to skip the patients without known status
            print('patient outcome not found for study id: ', study_id, flush=True)
            return None, False

        censored = patient_outcome.status.values[0] == dataset.const.CENSORED_STATUS
        partial = patient_outcome.status.values[0] == dataset.const.PARTIAL_STATUS
        time = patient_outcome.time.values[0]
        subtype = patient_outcome.subtype.values[0]
        interval = patient_outcome.interval.values[0]

        if self.classification_field is not None:
            cls_field = patient_outcome[self.classification_field].values[0]
            if self.classification_field == 'fbi':
                mapper = {'H-FBI': 1, 'H-HRD': 0, 'FBI-AMP High': 1, 'FBI-AMP Low': 0, 'No AMP': 0}
            elif self.classification_field == 'molecular':
                raise NotImplementedError
                mapper = {'mes': 0, 'imm': 1, 'diff': 2, 'pro': 3}
            if cls_field not in mapper:
                print('classification field not found: ', cls_field, flush=True)
                return None, False
            cls_field = mapper[cls_field]
            assert cls_field is not None
        else:
            cls_field = None
            if np.isnan(time) or (not isinstance(patient_outcome.status.values[0], str) and np.isnan(patient_outcome.status.values[0])):
                print('time or status is nan for non-classification task: ', study_id, flush=True)
                return None, False

        if self._subtypes is not None and subtype.lower() not in self._subtypes:
            print('subtype not found: ', subtype, flush=True)
            return None, False

        if partial:
            print('partial status found: ', study_id, flush=True)
            return None, False

        if False and len(graph[0]) < 2: # NOTE: disabled for now
            # print('graph has less than 2 nodes: ', study_id, flush=True)
            graph = graph[0][0]
            # todo: might not be a correct assumption : remove empty nodes
            # graph = utils.remove_isolated_nodes(graph)

            if self._transforms is not None:
                for transform in self._transforms:
                    graph = transform(graph)

            self.add_edge_type(graph)
            yield (graph, censored, partial, time, interval, cls_field, study_id, slide_type), True
        else:
            print('saving record')
            yield (record_path, censored, partial, time, interval, cls_field, study_id, slide_type), True

    def cls_weights(self):
        if self.classification_field is None:
            return None
        if self._cls_weights is not None:
            return self._cls_weights
        
        # replace the instance transform with a one-sample transform for faster processing while keeping the original transform
        org_instance_transform = self.get_instance_transform()
        self.set_instance_transform(lambda x: [x[0]])
        cls_weights = [x['he'][0][5] for x in self]

        # reset the instance transform
        self.set_instance_transform(org_instance_transform)

        cls_weights = np.bincount(cls_weights) # NOTE: this will have issue if the largest label doesn't appear in the dataset
        self._cls_weights = torch.tensor([1 - (w / cls_weights.sum()) for w in cls_weights], dtype=torch.float32)
        return self._cls_weights

    def set_instance_transform(self, transform):
        if transform is None:
            self._instance_transform = None
            return
        if not isinstance(transform, list):
            transform = [transform]
        self._instance_transform = transform

    def get_instance_transform(self):
        return self._instance_transform

    def __getitem__(self, item):
        # record = self._data_files[item]
        t = time_os.time()
        record = self._read_h5(item)
        if self._runtime_transforms:
            # record = copy.deepcopy(record)
            idx = 0
            for k in record:
                for trans in self._instance_transform:
                    record[k] = trans(record[k])
                
                for v in range(len(record[k])):
                    for transform in self._runtime_transforms:
                        g = transform(record[k][v][0])
                        if g is None:
                            continue
                        record[k][idx] = (g,) + record[k][v][1:]
                        idx += 1
        # print('time to read h5: ', time_os.time() - t)
        return record

    def stats(self, obj):
        rep = f"dataset size: {obj.__len__()}\n"

        df = pd.DataFrame(
            {'censor': obj.censor_status, 'study_id': obj.study_ids})

        rep += f"patient count: {len(df.study_id.unique())}\n"
        rep += f"censor count: {len(df.loc[df.censor == True].study_id.unique())}\n"

        rep += f"study ids: {df.study_id.values}\n"

        return rep

    def __repr__(self):
        return self.stats(self)


class MultiModalGraphSubDataset(dgl.data.utils.Subset):

    def __init__(self, dt: MultiModalGraphDataset, ids: typing.List[int],
                 include: bool = True, censor_portion: float = None) -> dgl.data.utils.Subset:
        """
        Selects a subset of the Graph Dataset based on study IDs
        Args:
            dt (MultiModalGraphDataset): input dataset
            ids (List[int]): study ids to select
            include (bool): whether "ids" are included or want to be excluded
        Return:
            (dgl.data.utils.Subset) a dataset with the selected study IDs
        """

        dt = copy.deepcopy(dt) # copy the dataset to avoid changing the original dataset
        self._transform = None
        self._instance_transform = None
        self.censor_portion = censor_portion
        dataset_idx = [i for i, d in enumerate(dt.study_ids) if d in ids]
        if not include:
            dataset_idx = [i for i in range(len(dt)) if i not in dataset_idx]
        status = [d for i, d in enumerate(dt.censor_status) if i in dataset_idx]
        self.indexes = {
            'censor': [i for i, c in enumerate(status) if c],
            'event': [i for i, c in enumerate(status) if not c]
        }
        super(MultiModalGraphSubDataset, self).__init__(dt, dataset_idx)
        if dt.classification_field is not None:
            cls_weights = [dt[idx]['he'][0][5] for idx in dataset_idx]
            print(cls_weights, len(cls_weights))
            cls_weights = np.bincount(cls_weights)
            self._cls_weights = torch.tensor([1 - (w / cls_weights.sum()) for w in cls_weights], dtype=torch.float32)
        else:
            self._cls_weights = None

    @property
    def study_ids(self):
        return [s for i, s in enumerate(self.dataset.study_ids) if i in self.indices]

    @property
    def censor_status(self):
        return [s for i, s in enumerate(self.dataset.censor_status) if i in self.indices]

    def set_transform(self, transform):
        if not isinstance(transform, list):
            transform = [transform]
        self._transform = transform

    def set_instance_transform(self, transform):
        self.dataset.set_instance_transform(transform)
        if transform is None:
            self._instance_transform = None
            return
        if not isinstance(transform, list):
            transform = [transform]
        self._instance_transform = transform

    def get_instance_transform(self):
        return self._instance_transform

    def disable_cache(self):
        self.dataset.disable_cache()

    def cls_weights(self):
        return self._cls_weights

    def __getitem__(self, item):
        if item >= self.__len__():
            raise IndexError('Index out of range error')
        if self.censor_portion is not None:
            index = self.indexes['event']
            p = np.random.uniform()
            if p < self.censor_portion:
                index = self.indexes['censor']
            item = index[item % len(index)]
        data = super().__getitem__(item)
        if self._transform:
            # data = copy.deepcopy(data)
            for k in data:
                for trans in self._instance_transform:
                    data[k] = trans(data[k])
                for v in range(len(data[k])):
                    for transform in self._transform:
                        data[k][v] = (transform(data[k][v][0]),) + data[k][v][1:]
        return data

    def __repr__(self):
        # make sensor portion null to go over indexes sequentially
        censor_portion = self.censor_portion
        self.censor_portion = None
        rep = self.dataset.stats(self) + f"censor portion: {self.censor_portion}\n"
        self.censor_portion = censor_portion
        return rep


def split_dataset(dg: MultiModalGraphDataset, split_study_ids: typing.List[int]) -> (GraphDataset, GraphDataset):
    """
    Splits the dataset into two dataset including and excluding the study ID lists
    Args:
        dg (MultiModalGraphDataset): graph dataset to break
        split_study_ids (List[int]): study ID list
    Return:
        (MultiModalGraphDataset, MultiModalGraphDataset): include and exclude datasets
    """
    include_set = MultiModalGraphSubDataset(dg, split_study_ids, include=True)
    exclude_set = MultiModalGraphSubDataset(dg, split_study_ids, include=False)
    return include_set, exclude_set


def k_fold_split_dataset(dg: MultiModalGraphDataset, k: int, censor_portion: float = None, heldout=False, cls_field = None, trial_run = False) -> typing.List[typing.Tuple]:
    """
    Splits dataset into K-folds based on study ids
    Args:
        dg (GraphDataset): graph dataset
        k (int): number of folds
        censor_portion (float): portion of censor cases in a batch
    Return:
        List[(GraphDataset, GraphDataset)]: list of train/test datasets
    """
    study_ids = dg.study_ids if not heldout else folding.get_heldout_training_study_ids(dg.dataset_name)
    study_ids = np.array(study_ids)
    graphs = []
    print('=============', dg.dataset_name, flush=True)
    for i, (train_study_ids, test_study_ids) in enumerate(folding.get_folded_study_ids(study_ids, k, dg.dataset_name, heldout, cls_field, trial_run=trial_run)):
        print('loading train of fold: ', i, flush=True)
        train_graph = MultiModalGraphSubDataset(dg, train_study_ids, censor_portion=censor_portion)
        print('loading test of fold: ', i, flush=True)
        test_graph = MultiModalGraphSubDataset(dg, test_study_ids) if test_study_ids is not None else None
        graphs.append((train_graph, test_graph))
    return graphs


def get_heldout_folds(dg: MultiModalGraphDataset):
    return {k: MultiModalGraphSubDataset(dg, v) for k, v in folding.get_heldout_study_ids(dg.dataset_name).items()}


class FastValidationDataset(torch.utils.data.Dataset):

    CENSOR_INDEX = 1
    PARTIAL_INDEX = 2
    TIME_INDEX = 3
    INTERVAL_INDEX = 4
    CLS_FIELD_INDEX = 5
    STUDY_ID_INDEX = 6

    def __init__(self, root_dir, dataset_name, valid_study_ids, modality_name):
        super(FastValidationDataset, self).__init__()

        self.dataset_name = dataset_name

        patient_files = glob.glob(os.path.join(root_dir, '*.pkl'))
        patient_files = [f for f in patient_files if 'summary' not in f]

        self.info = []
        for f in patient_files:
            with open(f, 'rb') as file:
                data = pickle.load(file)
                data = data[modality_name]

                if valid_study_ids is not None and data[0][self.STUDY_ID_INDEX] not in valid_study_ids:
                    continue

                self.info.append({
                    'study_id': data[0][self.STUDY_ID_INDEX],
                    'censor': data[0][self.CENSOR_INDEX],
                    'partial': data[0][self.PARTIAL_INDEX],
                    'time': data[0][self.TIME_INDEX],
                    'interval': data[0][self.INTERVAL_INDEX],
                    'cls_field': data[0][self.CLS_FIELD_INDEX],
                    'graph_files': [d[0] for d in data],
                })
        
    def __getitem__(self, index):

        class InnerDataset(torch.utils.data.Dataset):
            def __init__(self, patient):
                self.patient = patient

            def __len__(self):
                return len(self.patient['graph_files'])

            def __getitem__(self, index):
                patient = self.patient
                graph = dgl.load_graphs(patient['graph_files'][index])[0][0]
                return (
                    graph,
                    torch.tensor(patient['censor'], dtype=torch.long),
                    torch.tensor(patient['partial'], dtype=torch.long),
                    torch.tensor(patient['time'], dtype=torch.float32),
                    torch.tensor(patient['interval'], dtype=torch.long),
                    torch.tensor(patient['cls_field'], dtype=torch.long),
                    torch.tensor(patient['study_id'], dtype=torch.long),
                )
        
        return InnerDataset(self.info[index])


    def __len__(self):
        return len(self.info)

    def __repr__(self):
        rep = f"dataset name: {self.dataset_name}\n"
        rep += f"number of patients: {len(self.info)}\n"
        rep += f"patient study ids: {self.study_ids}\n"
        return rep
    
    @property
    def study_ids(self):
        return [p['study_id'] for p in self.info]
    
    @property
    def censor_status(self):
        return [p['censor'] for p in self.info]