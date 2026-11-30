import pathlib
from enum import Enum
from typing import List, Tuple
import os, tbparse
import pandas as pd
import numpy as np
import math
from models.resnet_block import ResnetBasic, ResnetBottleneck
import torch.nn as nn
import torch


def get_root_path():
    return pathlib.Path(__file__).parents[1]

class Tasks(Enum):
    EMOTION = "multiclass"
    AGE = "regression"
    GENDER = "binary"


class ModelType(Enum):
    SINGLETASK = 'Single Task'
    MULTITASK = 'Multi Task'


def find_files(folder, extension):
    ckpt_files = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith(extension):
                ckpt_files.append(os.path.join(root, file))
    return ckpt_files

def compute_metrics(folds : List[str]):
    df_all_folds = pd.DataFrame()
    
    for i, fold in enumerate(folds):
        dir = os.path.dirname(os.path.dirname(fold))
        reader = tbparse.SummaryReader(dir)
        df : pd.DataFrame = reader.scalars
        # df.to_csv(f'{i}.csv', index=False)
        test_metrics = df[df['tag'].str.startswith('test')]
        df_all_folds = pd.concat([df_all_folds, test_metrics])

    accuracy = df_all_folds[df_all_folds['tag'] == 'test_accuracy']['value'].tolist()
    f1_score = df_all_folds[df_all_folds['tag'] == 'test_f1_score']['value'].tolist()
    loss = df_all_folds[df_all_folds['tag'] == 'test_loss']['value'].tolist()

    data = {
        'accuracy': {
            'mean': float(np.mean(accuracy)),
            'std': float(np.std(accuracy)),
        },
        
        'f1_score': {
            'mean': float(np.mean(f1_score)),
            'std': float(np.std(f1_score)),
        },
        
        'loss': {
            'mean': float(np.mean(loss)),
            'std': float(np.std(loss)),
        }
    }

    return data


def write_to_file(folder : str, data : dict):
    import yaml
    with open(os.path.join(folder, 'metrics.yaml'), 'w') as f:
        yaml.dump(data, f)


def compute_kfold_metrics(folder : str, extension = '.ckpt'):
    files = find_files(folder, extension)
    metrics = dict()
    for model in os.listdir(folder):
        folds_path = [f for f in files if model in f]
        data = compute_metrics(folds_path)
        metrics[model] = data
    write_to_file(folder, metrics)


def create_hidden_channels_MLP(in_channels : int, num_classes : int, hidden_channels : list = None, end = 64, drop_first = False):
    if not hidden_channels:
        hidden_channels = [2**i for i in range(round(math.log2(end)), round(math.log2(in_channels)))]
        hidden_channels.append(in_channels)
        hidden_channels.reverse()
        hidden_channels.append(num_classes)
    else:
        hidden_channels[-1] = num_classes
    
    if num_classes == 0:
        hidden_channels.pop(-1)
    
    if drop_first:
        hidden_channels.pop(0)

    return hidden_channels


def make_resnet_blocks(emb_dim: int, kernel: int = 3, stride: int = 2, first_feature_dim: int = 32, last_feature_dim: int = 768) -> Tuple[nn.Sequential, int]:
    num_blocks = []

    x = emb_dim
    while x >= 1:
        x = x // stride
        num_blocks.append(x)
    
    num_blocks.pop(0)
    
    blocks = [ResnetBasic(1, first_feature_dim, kernel, stride)]
    
    i = round(math.log2(first_feature_dim))
    for _ in num_blocks:
        start = 2**i
        end = min(2**(i+1), last_feature_dim)
        blocks.append(ResnetBasic(start, end, kernel, stride))
        if end == last_feature_dim: break
        i += 1
        
    return nn.Sequential(*blocks), last_feature_dim


def nearest_power(n):
    power = 1
    while power * 2 <= n:
        power *= 2
    
    return power


def create_hidden_channels_MLP_resnet(in_channels: int, num_classes: int, end: int = 64):
    power = nearest_power(in_channels)
    hidden_channels = [power]
    for _ in range(10):
        power = power//2
        hidden_channels.append(power) if power >= end else None
    hidden_channels.append(num_classes)
    return hidden_channels


def compute_num_blocks(emb_dim: int, stride: int, pool: int = None):
    x = emb_dim
    
    if pool:
        x = x // stride
        num_blocks = [x]
    else:
        num_blocks = []

    while x >= 1:
        x = x // stride if not pool else x // (stride * pool)
        num_blocks.append(x)
    
    return num_blocks


def make_resnet_blocks_like_bottleneck(emb_dim: int, kernel: int = 3, stride: int = 2, pool: int = 2, first_feature_dim: int = 32, last_feature_dim: int = 768) -> Tuple[nn.Sequential, int]:
    if emb_dim == 128:
        block0 = ResnetBasic(1, first_feature_dim, kernel, stride)
        block1 = ResnetBasic(first_feature_dim, 128, kernel, stride)
        block2 = nn.AvgPool1d(2, stride=None) if pool else nn.Identity()
        return nn.Sequential(block0, block1, block2), 128
    
    num_blocks = compute_num_blocks(emb_dim, stride, pool)
    blocks = [ResnetBasic(1, first_feature_dim, kernel, stride)]
    
    i = round(math.log2(first_feature_dim))
    for _ in num_blocks:
        start = 2**i
        end = min(2**(i+1), last_feature_dim)
        blocks.append(ResnetBasic(start, end, kernel, stride))
        blocks.append(nn.AvgPool1d(2, stride=None)) if pool else None
        if end == last_feature_dim: break
        i += 1
        
    return nn.Sequential(*blocks), last_feature_dim


def make_resnet_hybrid_blocks(emb_dim: int, stride: int = 2, first_feature_dim: int = 64, last_feature_dim: int = 768, pool: int = 2):
    if emb_dim == 128:
        block0 = ResnetBasic(1, 64)
        block1 = ResnetBottleneck(64, 128)
        return nn.Sequential(block0, block1), 128
    
    num_blocks = compute_num_blocks(emb_dim, stride, pool)
    
    blocks = [ResnetBasic(1, first_feature_dim)]
    i = round(math.log2(first_feature_dim))
    
    for _ in num_blocks:
        start = 2**i
        end = min(2**(i+1), last_feature_dim)
        blocks.append(ResnetBottleneck(start, end, stride))
        if end == last_feature_dim: break
        i += 1
    
    return nn.Sequential(*blocks), end


def make_resnet_bottleneck_blocks(emb_dim: int, num_block: int = 3):
    power = nearest_power(emb_dim)
    blocks = []
    for i in range(num_block):
        start = 1 if i == 0 else power * 2
        blocks.append(ResnetBottleneck(start, power * 2))
    return nn.Sequential(*blocks), power * 2


def create_hidden_channels_MLP2(in_channels: int, num_classes: int, end: int = 64):
    power = nearest_power(in_channels)
    hidden_channels = [in_channels]
    for _ in range(10):
        power = power//2
        hidden_channels.append(power) if power >= end else None
    hidden_channels.append(num_classes)
    return hidden_channels


if __name__ == '__main__':
    emb = 128
    x = torch.randn(2, 1, emb)
    blocks, _ = make_resnet_blocks(emb)
    print(blocks)
    out = blocks(x)
    print(out.shape)

    # x = torch.randn(2, 1, emb)
    # blocks, end = make_resnet_blocks_like_bottleneck(emb, first_feature_dim=64)
    # print(f"end: {end}")
    # print(blocks)
    # out = blocks(x)
    # print(out.shape)
    # print(create_hidden_channels_MLP_resnet(emb, 2, 128))

def load_init_checkpoint(model : nn.Module, ckpt_path : str, exclude_prefixes : Tuple[str, ...] = ("gradnorm.",)):
    '''
    Initializes the model weights from a checkpoint trained on another dataset (e.g. CREMA-D -> RAVDESS fine-tuning).
    Unlike resuming a training (Trainer.fit(ckpt_path=...)), only the weights are loaded: optimizer, scheduler and
    epoch counter start from scratch.

    The tensors whose shape differs from the current model (e.g. the last layer of the emotion head, 6 vs 8 classes)
    are discarded and keep their random initialization. The tensors starting with one of `exclude_prefixes` are not
    loaded (by default the GradNorm task weights, which are re-initialized to 1 for the new dataset).

    Args:
        model (nn.Module): the model to initialize.
        ckpt_path (str): path to the .ckpt file.
        exclude_prefixes (tuple): prefixes of the state_dict keys not to be loaded.
    '''
    print(f"[init_ckpt] Loading weights from: {ckpt_path}")
    ckpt_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    model_state = model.state_dict()

    to_load, shape_mismatch, excluded = {}, [], []
    for k, v in ckpt_state.items():
        if k.startswith(exclude_prefixes):
            excluded.append(k)
        elif k in model_state and model_state[k].shape != v.shape:
            shape_mismatch.append(f"{k}: ckpt {tuple(v.shape)} vs model {tuple(model_state[k].shape)}")
        else:
            to_load[k] = v

    missing, unexpected = model.load_state_dict(to_load, strict=False)
    # missing keys that are not explained by a shape mismatch or by an exclusion are suspicious
    discarded = {s.split(":")[0] for s in shape_mismatch} | set(excluded)
    really_missing = [k for k in missing if k not in discarded]

    print(f"[init_ckpt] tensors in ckpt: {len(ckpt_state)} | in model: {len(model_state)} | loaded: {len(to_load) - len(unexpected)}")
    print(f"[init_ckpt] discarded for shape mismatch (re-initialized): {len(shape_mismatch)}")
    for s in shape_mismatch:
        print(f"[init_ckpt]    {s}")
    print(f"[init_ckpt] excluded by prefix {exclude_prefixes} (re-initialized): {excluded}")
    print(f"[init_ckpt] missing in ckpt (re-initialized): {len(really_missing)} {really_missing[:20]}")
    print(f"[init_ckpt] unexpected (in ckpt, not in model, ignored): {len(unexpected)} {list(unexpected)[:20]}")
    if really_missing or unexpected:
        print("[init_ckpt] WARNING: the checkpoint does not match the model architecture (check the configuration files)")
    return {"shape_mismatch": shape_mismatch, "excluded": excluded, "missing": really_missing, "unexpected": list(unexpected)}
