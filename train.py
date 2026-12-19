import sys
import json
import argparse
import logging
import re
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

sys.path.insert(0, 'CrossMamba')

from mamba_block import CrossBlock as Cross_Block
from cross_mamba_simple import Mamba as Cross_Mamba
from functools import partial
from mamba_ssm.ops.triton.layernorm import RMSNorm

class DualCrossMambaModel(nn.Module):
    
    def __init__(self, rgb_shape=(1, 16, 5, 5), event_shape=(1, 64, 72, 72), 
                 d_model=256, d_state=16, num_classes=3, 
                 use_covariance=True, dropout=0.1):
        super(DualCrossMambaModel, self).__init__()
        
        self.rgb_shape = rgb_shape
        self.event_shape = event_shape
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_covariance = use_covariance

        rgb_dim = np.prod(rgb_shape[1:])
        event_dim = np.prod(event_shape[1:])

        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        
        self.event_proj = nn.Sequential(
            nn.Linear(event_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

        self.cross_mamba_path1 = Cross_Block(
            d_model,
            mixer_cls=partial(Cross_Mamba, d_state=d_state, d_conv=4, expand=2),
            norm_cls=partial(RMSNorm, eps=1e-5),
            fused_add_norm=False,
        )
        
        self.cross_mamba_path1_bw = Cross_Block(
            d_model,
            mixer_cls=partial(Cross_Mamba, d_state=d_state, d_conv=4, expand=2),
            norm_cls=partial(RMSNorm, eps=1e-5),
            fused_add_norm=False,
        )

        self.cross_mamba_path2 = Cross_Block(
            d_model,
            mixer_cls=partial(Cross_Mamba, d_state=d_state, d_conv=4, expand=2),
            norm_cls=partial(RMSNorm, eps=1e-5),
            fused_add_norm=False,
        )
        
        self.cross_mamba_path2_bw = Cross_Block(
            d_model,
            mixer_cls=partial(Cross_Mamba, d_state=d_state, d_conv=4, expand=2),
            norm_cls=partial(RMSNorm, eps=1e-5),
            fused_add_norm=False,
        )

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

    
    def compute_covariance_matrix(self, features):

        if features.dim() == 3:
            features = features.mean(dim=1)  # [batch_size, feature_dim]
        
        batch_size = features.size(0)

        if batch_size == 1:
            feature_dim = features.size(1)
            return torch.eye(feature_dim, device=features.device, dtype=features.dtype)

        mean = torch.mean(features, dim=0, keepdim=True)
        centered = features - mean

        n = max(batch_size - 1, 1)
        cov_matrix = torch.mm(centered.t(), centered) / n

        cov_matrix = torch.clamp(cov_matrix, min=-1e6, max=1e6)
        
        return cov_matrix
    
    def forward(self, rgb_features, event_features):
        batch_size = rgb_features.size(0)

        if rgb_features.dim() == 5:
            rgb_features = rgb_features.squeeze(1)
        elif rgb_features.dim() == 4:
            pass
        else:
            logger.warning(f"Error: {rgb_features.shape}")
        
        if event_features.dim() == 5:
            event_features = event_features.squeeze(1)
        elif event_features.dim() == 4:
            pass
        else:
            logger.warning(f"Error: {event_features.shape}")

        rgb_flat = rgb_features.view(batch_size, -1)
        event_flat = event_features.view(batch_size, -1)

        rgb_proj = self.rgb_proj(rgb_flat)
        event_proj = self.event_proj(event_flat)

        rgb_cov = None
        event_cov = None
        if self.use_covariance:
            rgb_cov = self.compute_covariance_matrix(rgb_proj)
            event_cov = self.compute_covariance_matrix(event_proj)

        rgb_seq = rgb_proj.unsqueeze(1)
        event_seq = event_proj.unsqueeze(1)

        for_residual = None
        path1_fw, for_residual = self.cross_mamba_path1(event_seq, rgb_seq, for_residual, inference_params=None)
        path1_fw = path1_fw + for_residual if for_residual is not None else path1_fw

        back_residual = None
        backward_q = torch.flip(event_seq, [1])
        backward_v = torch.flip(rgb_seq, [1])
        path1_bw, back_residual = self.cross_mamba_path1_bw(backward_q, backward_v, back_residual, inference_params=None)
        path1_bw = path1_bw + back_residual if back_residual is not None else path1_bw
        path1_bw = torch.flip(path1_bw, [1])

        path1_out = path1_fw + path1_bw
        path1_out = path1_out.squeeze(1)

        for_residual = None
        path2_fw, for_residual = self.cross_mamba_path2(rgb_seq, event_seq, for_residual, inference_params=None)
        path2_fw = path2_fw + for_residual if for_residual is not None else path2_fw

        back_residual = None
        backward_q = torch.flip(rgb_seq, [1])
        backward_v = torch.flip(event_seq, [1])
        path2_bw, back_residual = self.cross_mamba_path2_bw(backward_q, backward_v, back_residual, inference_params=None)
        path2_bw = path2_bw + back_residual if back_residual is not None else path2_bw
        path2_bw = torch.flip(path2_bw, [1])

        path2_out = path2_fw + path2_bw
        path2_out = path2_out.squeeze(1)

        fused = torch.cat([path1_out, path2_out], dim=-1)
        fused = self.fusion(fused)

        logits = self.classifier(fused)
        
        return logits, rgb_cov, event_cov


class MicroExpressionDataset(Dataset):
    
    def __init__(self, pairs_data, label2idx):
        self.pairs_data = pairs_data
        self.label2idx = label2idx
    
    def __len__(self):
        return len(self.pairs_data)
    
    def __getitem__(self, idx):
        pair = self.pairs_data[idx]

        if 'rgb_features' in pair or 'rgb_data' in pair:
            rgb_data = pair.get('rgb_features') or pair.get('rgb_data')
            if isinstance(rgb_data, list):
                rgb_features = torch.from_numpy(np.array(rgb_data)).float()
            elif isinstance(rgb_data, np.ndarray):
                rgb_features = torch.from_numpy(rgb_data).float()
            else:
                rgb_features = torch.tensor(rgb_data, dtype=torch.float32)

        if 'event_features' in pair or 'event_data' in pair:
            event_data = pair.get('event_features') or pair.get('event_data')
            if isinstance(event_data, list):
                event_features = torch.from_numpy(np.array(event_data)).float()
            elif isinstance(event_data, np.ndarray):
                event_features = torch.from_numpy(event_data).float()
            else:
                event_features = torch.tensor(event_data, dtype=torch.float32)
        label = self.label2idx[pair['label']]
        label_str = pair['label']
        sample_id = pair.get('id', f'sample_{idx}')
        
        return rgb_features, event_features, label, label_str, sample_id


def load_labels(label_file):
    label2idx = {}
    idx2label = {}
    
    with open(label_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                emotion = parts[1]
                if emotion not in label2idx:
                    idx = len(label2idx)
                    label2idx[emotion] = idx
                    idx2label[idx] = emotion

    return label2idx, idx2label


def load_pairs_data(pairs_json):
    with open(pairs_json, 'r', encoding='utf-8') as f:
        pairs_data = json.load(f)
    return pairs_data


def extract_subject_id(pair):
    if 'id' in pair:
        parts = pair['id'].split('_', 1)
        if len(parts) > 0:
            return parts[0]
    if 'rgb' in pair:
        match = re.search(r'sub(\d+)', pair['rgb'])
        if match:
            return match.group(1)
    return None


def get_all_subjects(pairs_data):
    subjects = set()
    for pair in pairs_data:
        subject = extract_subject_id(pair)
        if subject:
            subjects.add(subject)
    return sorted(list(subjects))


def split_dataset_loso(pairs_data, test_subject):
    train_pairs = []
    test_pairs = []
    
    for pair in pairs_data:
        subject = extract_subject_id(pair)
        if subject == test_subject:
            test_pairs.append(pair)
        else:
            train_pairs.append(pair)
    return train_pairs, test_pairs


def recognition_evaluation(final_gt, final_pred):
    try:
        UF1 = f1_score(final_gt, final_pred, average='macro', zero_division=0)
        UAR = recall_score(final_gt, final_pred, average='macro', zero_division=0)
        return UF1, UAR
    except Exception as e:
        return 0.0, 0.0
