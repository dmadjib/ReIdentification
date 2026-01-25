"""
Dataset loaders for Person Re-Identification
Supports Market-1501 and DukeMTMC-reID datasets
"""

import os
import re
from PIL import Image
import torch
from torch.utils.data import Dataset


class ReIDDataset(Dataset):
    """
    Base class for ReID datasets (Market-1501, DukeMTMC, etc.)
    
    Dataset structure:
    - bounding_box_train/: training images
    - bounding_box_test/: gallery images  
    - query/: query images
    
    Image naming pattern: XXXX_cY_...
    - XXXX: person ID
    - cY: camera ID
    """
    
    dataset_name = "ReID"
    
    def __init__(self, root, subset='train', transform=None):
        """
        Args:
            root (str): Root directory of dataset
            subset (str): 'train', 'query', or 'gallery'
            transform: Image transforms
        """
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
        """
        Returns:
            img (Tensor): Image tensor
            pid (int): Person ID label (mapped to 0-based index)
            camid (int): Camera ID
            img_path (str): Image path
        """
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


def collate_fn_reid(batch):
    """
    Custom collate function for ReID datasets
    
    Args:
        batch: List of tuples (img, label, camid, img_path)
    
    Returns:
        imgs (Tensor): Batch of images [B, C, H, W]
        labels (Tensor): Batch of labels [B]
        camids (Tensor): Batch of camera IDs [B]
    """
    imgs, labels, camids, _ = zip(*batch)
    
    imgs = torch.stack(imgs, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    camids = torch.tensor(camids, dtype=torch.long)
    
    return imgs, labels, camids
