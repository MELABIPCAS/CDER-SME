import os
import re
import numpy as np
import torch
import torch.nn as nn
import cv2
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class STSTNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(STSTNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels=3, kernel_size=3, padding=2)
        self.conv2 = nn.Conv2d(in_channels, out_channels=5, kernel_size=3, padding=2)
        self.conv3 = nn.Conv2d(in_channels, out_channels=8, kernel_size=3, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(3)
        self.bn2 = nn.BatchNorm2d(5)
        self.bn3 = nn.BatchNorm2d(8)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.relu(x1)
        x1 = self.bn1(x1)
        x1 = self.maxpool(x1)
        x1 = self.dropout(x1)
        x2 = self.conv2(x)
        x2 = self.relu(x2)
        x2 = self.bn2(x2)
        x2 = self.maxpool(x2)
        x2 = self.dropout(x2)
        x3 = self.conv3(x)
        x3 = self.relu(x3)
        x3 = self.bn3(x3)
        x3 = self.maxpool(x3)
        x3 = self.dropout(x3)
        x = torch.cat((x1, x2, x3), 1)
        x = self.avgpool(x)
        return x


class FlowFeatureDataset(Dataset):
    def __init__(self, feature_file, resize_size=(28, 28)):
        self.resize_size = resize_size
        try:
            self.features = np.load(feature_file)
            if len(self.features.shape) == 3:
                self.features = self.features[np.newaxis, ...]
            elif len(self.features.shape) != 4:
                raise ValueError("Error")
        except Exception as e:
            print("Error")
            self.features = np.zeros((0, 28, 28, 3), dtype=np.float32)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        img = self.features[idx]  # (H, W, 3)
        img_min = np.min(img, axis=(0, 1), keepdims=True)
        img_max = np.max(img, axis=(0, 1), keepdims=True)
        if np.any(img_max == img_min):
            img = np.zeros_like(img, dtype=np.float32)
        else:
            img = (img - img_min) / (img_max - img_min + 1e-8)
        img = cv2.resize(img, self.resize_size, interpolation=cv2.INTER_LINEAR)
        img = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)
        return img


def visualize_features(features, output_dir, subdir):
    os.makedirs(output_dir, exist_ok=True)

    if len(features.shape) == 3:
        features = features[np.newaxis, ...]
    
    for i in range(features.shape[0]):
        os_flow = features[i, :, :, 0]
        v_flow = features[i, :, :, 1]
        u_flow = features[i, :, :, 2]

        def normalize_for_vis(flow):
            flow_min = np.min(flow)
            flow_max = np.max(flow)
            if flow_max == flow_min:
                print("Error")
                return np.zeros_like(flow, dtype=np.uint8)
            return ((flow - flow_min) / (flow_max - flow_min + 1e-8) * 255).astype(np.uint8)
        
        os_flow_vis = normalize_for_vis(os_flow)
        v_flow_vis = normalize_for_vis(v_flow)
        u_flow_vis = normalize_for_vis(u_flow)

        cv2.imwrite(os.path.join(output_dir, f"os_flow_{i:05d}.png"), os_flow_vis)
        cv2.imwrite(os.path.join(output_dir, f"v_flow_{i:05d}.png"), v_flow_vis)
        cv2.imwrite(os.path.join(output_dir, f"u_flow_{i:05d}.png"), u_flow_vis)

        h, w = os_flow_vis.shape
        combined = np.zeros((h + 30, w * 3, 3), dtype=np.uint8)
        combined[30:, :w] = cv2.cvtColor(os_flow_vis, cv2.COLOR_GRAY2BGR)
        combined[30:, w:2*w] = cv2.cvtColor(v_flow_vis, cv2.COLOR_GRAY2BGR)
        combined[30:, 2*w:] = cv2.cvtColor(u_flow_vis, cv2.COLOR_GRAY2BGR)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(combined, f'os_flow (Frame {i})', (10, 20), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, f'v_flow (Frame {i})', (w + 10, 20), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, f'u_flow (Frame {i})', (2*w + 10, 20), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        cv2.imwrite(os.path.join(output_dir, f"flow_visualization_{i:05d}.png"), combined)
        
        print("Error")


def extract_features(feature_file, model, output_dir, subdir, device='cpu', batch_size=16):
    if not os.path.exists(feature_file):
        print("Error")
        return torch.empty(0, 512)

    try:
        features = np.load(feature_file)
        visualize_features(features, output_dir, subdir)
    except Exception as e:
        print("Error")
    
    dataset = FlowFeatureDataset(feature_file)
    if len(dataset) == 0:
        return torch.empty(0, 512)
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    feats = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            f = model(batch)
            feats.append(f.cpu())
    
    if not feats:
        return torch.empty(0, 512)
    
    feats = torch.cat(feats, dim=0)
    return feats


def process_flow_features(flow_root, output_root, device='cpu'):
    if not os.path.exists(flow_root):
        print("Error")
        return
    
    os.makedirs(output_root, exist_ok=True)

    pattern = re.compile(r'\d{3}')
    subdirs = [d for d in os.listdir(flow_root) if os.path.isdir(os.path.join(flow_root, d)) and pattern.match(d)]
    
    if not subdirs:
        print("Error")
        return
    
    model = STSTNet().to(device)
    
    for subdir in tqdm(sorted(subdirs), desc="resloving"):
        try:
            flow_dir = os.path.join(flow_root, subdir)
            output_dir = os.path.join(output_root, subdir)

            seg_pattern = re.compile(r'seg_\d+')
            seg_dirs = [d for d in os.listdir(flow_dir) if os.path.isdir(os.path.join(flow_dir, d)) and seg_pattern.match(d)]

            
            for seg_subdir in sorted(seg_dirs):
                try:
                    seg_flow_dir = os.path.join(flow_dir, seg_subdir)
                    feature_file = os.path.join(seg_flow_dir, 'features.npy')
                    seg_output_dir = os.path.join(output_dir, seg_subdir)
                    os.makedirs(seg_output_dir, exist_ok=True)
                    

                    subdir_label = f"{subdir}/{seg_subdir}"
                    feats = extract_features(feature_file, model, seg_output_dir, subdir_label, device=device)

                    output_path = os.path.join(seg_output_dir, 'features.npy')
                    np.save(output_path, feats.numpy())
                    print(f"[OK] {subdir_label} sloving {output_path}")
                
                except Exception as e:
                    print("Error")
        
        except Exception as e:
            print("Error")