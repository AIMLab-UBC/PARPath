import io
import time
import zipfile
import dgl
from dgl.dataloading import GraphCollator
from PIL import Image
import numpy as np
import torch
import torchvision.transforms.functional as F
from tqdm import tqdm

from data_workflow.histocartography_extension.graph_builder import FEATURES, CENTROID


PATCH_NAME_ATTR_KEY = 'patch_name'
SLIDE_NAME_ATTR_KEY = 'slide_name'


def is_lazy_graph(graph):
    is_lazy = FEATURES in graph.ndata
    return is_lazy


def get_patch_name(graph):
    return getattr(graph, PATCH_NAME_ATTR_KEY)


def get_slide_name(graph):
    return getattr(graph, SLIDE_NAME_ATTR_KEY)


def set_patch_name(graph, patch_name):
    setattr(graph, PATCH_NAME_ATTR_KEY, patch_name)


def set_slide_name(graph, slide_name):
    setattr(graph, SLIDE_NAME_ATTR_KEY, slide_name)


import multiprocessing

def process_cell(centroid, img):
    x, y = centroid
    x, y = int(x), int(y)
    x, y = max(0, x - 36), max(0, y - 36)
    if x + 72 > img.width:
        x = img.width - 72
    if y + 72 > img.height:
        y = img.height - 72
    cell = img.crop((x, y, x + 72, y + 72))

    # Resize the image to 224x224
    cell = cell.resize((224, 224), Image.BILINEAR)
    cell = F.to_tensor(cell)
    cell = F.normalize(cell, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return cell

def collate_fn(graphs, modalities, patch_extractor, batch_size):
    real_dict = {}
    for s in modalities:
        if s not in real_dict:
            real_dict[s] = []
        for elem in graphs:
            real_dict[s] += elem[s]
        ## Process graph features
        for elem in tqdm(real_dict[s], desc='Lazy feature extraction'):
            g = elem[0]
            slide_name = get_slide_name(g)
            patch_name = get_patch_name(g)

            with zipfile.ZipFile(slide_name, 'r') as slide_zip:
                img = Image.open(io.BytesIO(slide_zip.read(patch_name)))
                centroids = g.ndata[CENTROID].numpy()

                # with multiprocessing.Pool() as pool:
                #     stack = pool.starmap(process_cell, [(centroid, img) for centroid in centroids])
                
                t = time.time()
                stack = []
                for centroid in centroids:
                    stack.append(process_cell(centroid, img))
                img = torch.stack(stack, dim=0)
                print('cell processing time:', time.time() - t, flush=True)

                t = time.time()
                # Batch-wise feature extraction
                features = []
                for i in tqdm(range(0, img.size(0), batch_size), desc='Extracting features', disable=True):
                    img_batch = img[i:i + batch_size].to('cuda')
                    batch_feat = patch_extractor(img_batch)
                    if len(batch_feat.size()) == 1:
                        batch_feat = batch_feat.unsqueeze(0)
                    features.append(batch_feat.cpu())
                features = torch.cat(features, dim=0)
                g.ndata[FEATURES] = features
                print('feature extraction time:', time.time() - t, flush=True)

    col = GraphCollator().collate
    new_batch = {k: col(v) for k, v in real_dict.items()}
    return new_batch
