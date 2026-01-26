"""
Dataset utilities for loading and transforming images
"""

import os
import re

import torch
from torch.utils.data import Dataset
import gdown
from PIL import Image
import torchvision.transforms as T


def get_transforms(training=True, height=384, width=190):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    normalize = T.Normalize(mean=mean, std=std)
    
    if training:
        transform_list = [
            T.Resize((height, width)),
            T.RandomHorizontalFlip(p=0.5),
        ]
        
        pad = 10
        transform_list.extend([
            T.Pad(pad),
            T.RandomCrop((height, width))
        ])
        
        transform_list.append(
            T.ColorJitter(brightness=0.15)
        )

        transform_list.extend([
            T.ToTensor(),
            normalize,
        ])
        
        return T.Compose(transform_list)
    else:
        return T.Compose([
            T.Resize((height, width)),
            T.ToTensor(),
            normalize
        ])


class ReIDDataset(Dataset):
    dataset_name = "ReID"
    
    def __init__(self, root, subset="train", transform=None):
        self.transform = transform
        
        folder_map = {
            'train': 'bounding_box_train',
            'query': 'query',
            'gallery': 'bounding_box_test'
        }
        
        if subset not in folder_map:
            raise ValueError(f"Invalid subset: {subset}")
        
        self.data_dir = os.path.join(root, folder_map[subset])
        
        self.img_paths = []
        self.pids = []
        self.camids = []
        
        self._load_data()
        
        self.unique_pids = sorted(set(self.pids))
        self.pid_to_label = {pid: label for label, pid in enumerate(self.unique_pids)}
        
        print(f"{self.dataset_name} {subset}: {len(self.img_paths)} images, {len(self.unique_pids)} identities")
    
    def _load_data(self):
        """Load image paths and extract person IDs and camera IDs"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Directory not found: {self.data_dir}")
        
        pattern = re.compile(r'([-\d]+)_c(\d)')
        
        for img_name in sorted(os.listdir(self.data_dir)):
            if not img_name.endswith('.jpg'):
                continue
            
            match = pattern.search(img_name)
            if match:
                pid = int(match.group(1))
                camid = int(match.group(2))
                
                if pid <= 0:
                    continue
                
                img_path = os.path.join(self.data_dir, img_name)
                self.img_paths.append(img_path)
                self.pids.append(pid)
                self.camids.append(camid)
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        camid = self.camids[idx]
        
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        label = self.pid_to_label[self.pids[idx]]
        
        return img, label, camid, img_path


class Market1501Dataset(ReIDDataset):
    dataset_name = "Market-1501"


class DukeMTMCDataset(ReIDDataset):
    dataset_name = "DukeMTMC-reID"


def download_datasets():
    """Download and extract required datasets"""
    os.makedirs("datasets", exist_ok=True)

    # Market-1501
    market_id = "0B8-rUzbwVRk0c054eEozWG9COHM"
    market_path = "datasets/market1501.zip"
    if not os.path.exists('datasets/Market-1501-v15.09.15'):
        gdown.cached_download(url=f"https://drive.google.com/uc?id={market_id}", 
                             path=market_path, postprocess=gdown.extractall)

    # DukeMTMC-reID
    duke_id = "1jjE85dRCMOgRtvJ5RQV9-Afs-2_5dY3O"
    duke_path = "datasets/dukemtmc-reid.zip"
    if not os.path.exists('datasets/DukeMTMC-reID'):
        gdown.cached_download(url=f"https://drive.google.com/uc?id={duke_id}", 
                             path=duke_path, postprocess=gdown.extractall)

    # PETA
    peta_img_id = "1tee-eNyo9jXY7OY1Aa6bFmHCLVb3ajS9"
    peta_lbl_id = "1zzdhzDa41DKcoAhyD7ZydrxjBwAPbIWG"
    if not os.path.exists('datasets/images'):  # PETA extraction folder
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_img_id}", 
                             path="datasets/peta.zip", postprocess=gdown.extractall)
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_lbl_id}", 
                             path="datasets/peta_labels.mat")

    # TODO : Importer labels attributs DukeMTMC-reID
    # TODO : Importer labels attributs Market-1501


def load_dataset(dataset_name, data_dir, train_transform=None, test_transform=None):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    
    # Select dataset class
    if dataset_name == "Market-1501":
        dataset_cls = Market1501Dataset
    elif dataset_name == "DukeMTMC-reID": 
        dataset_cls = DukeMTMCDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Must be 'Market-1501' or 'DukeMTMC-reID'")
     
    # Load full datasets
    full_train_dataset = dataset_cls(root=data_dir, subset='train', transform=train_transform)
    # We create a separate instance for validation to have different transforms
    full_val_dataset = dataset_cls(root=data_dir, subset='train', transform=test_transform)
    
    gallery_dataset = dataset_cls(root=data_dir, subset='gallery', transform=test_transform)
    query_dataset = dataset_cls(root=data_dir, subset='query', transform=test_transform)
    
    # Create validation split from training set (10% of training)
    num_train = len(full_train_dataset)
    num_val = int(0.1 * num_train)
    
    # Random split indices (use a fixed seed for consistency if needed, but here we just ensure same indices)
    torch.manual_seed(42)
    indices = torch.randperm(num_train).tolist()
    train_indices = indices[num_val:]
    val_indices = indices[:num_val]
    
    # Create subsets
    train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)
    
    return train_dataset, val_dataset, gallery_dataset, query_dataset

