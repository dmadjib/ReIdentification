"""
Dataset loaders for Person Re-Identification
Supports Market-1501 and DukeMTMC-reID datasets
"""

import os
import re
from PIL import Image
import torch
from torch.utils.data import Dataset


class Market1501Dataset(Dataset):
    """
    Market-1501 Dataset
    
    Dataset structure:
    - bounding_box_train/: training images
    - bounding_box_test/: gallery images  
    - query/: query images
    
    Image naming: 0001_c1s1_000151_01.jpg
    - 0001: person ID
    - c1: camera ID
    - s1: sequence
    - 000151: frame number
    """
    
    def __init__(self, root, subset='train', transform=None):
        """
        Args:
            root (str): Root directory of Market-1501 dataset
            subset (str): 'train', 'query', or 'gallery'
            transform: Image transforms
        """
        self.root = root
        self.subset = subset
        self.transform = transform
        
        # Get the correct folder
        if subset == 'train':
            self.data_dir = os.path.join(root, 'bounding_box_train')
        elif subset == 'query':
            self.data_dir = os.path.join(root, 'query')
        elif subset == 'gallery':
            self.data_dir = os.path.join(root, 'bounding_box_test')
        else:
            raise ValueError(f"Invalid subset: {subset}")
        
        # Load image paths and labels
        self.img_paths = []
        self.pids = []  # Person IDs
        self.camids = []  # Camera IDs
        
        self._load_data()
        
        # Get unique person IDs
        self.unique_pids = sorted(list(set(self.pids)))
        self.pid_to_label = {pid: label for label, pid in enumerate(self.unique_pids)}
        
        print(f"Market-1501 {subset}: {len(self.img_paths)} images, {len(self.unique_pids)} identities")
    
    def _load_data(self):
        """Load image paths and extract person IDs and camera IDs"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Directory not found: {self.data_dir}")
        
        pattern = re.compile(r'([-\d]+)_c(\d)')
        
        for img_name in sorted(os.listdir(self.data_dir)):
            if not img_name.endswith('.jpg'):
                continue
            
            # Parse filename
            match = pattern.search(img_name)
            if match:
                pid = int(match.group(1))
                camid = int(match.group(2))
                
                # Skip junk images (pid == -1 or pid == 0)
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
        pid = self.pids[idx]
        camid = self.camids[idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform is not None:
            img = self.transform(img)
        
        # Map person ID to label
        label = self.pid_to_label[pid]
        
        return img, label, camid, img_path


class DukeMTMCDataset(Dataset):
    """
    DukeMTMC-reID Dataset
    
    Dataset structure similar to Market-1501:
    - bounding_box_train/: training images
    - bounding_box_test/: gallery images  
    - query/: query images
    
    Image naming: 0001_c1_f0044158.jpg
    - 0001: person ID
    - c1: camera ID
    - f0044158: frame number
    """
    
    def __init__(self, root, subset='train', transform=None):
        """
        Args:
            root (str): Root directory of DukeMTMC-reID dataset
            subset (str): 'train', 'query', or 'gallery'
            transform: Image transforms
        """
        self.root = root
        self.subset = subset
        self.transform = transform
        
        # Get the correct folder
        if subset == 'train':
            self.data_dir = os.path.join(root, 'bounding_box_train')
        elif subset == 'query':
            self.data_dir = os.path.join(root, 'query')
        elif subset == 'gallery':
            self.data_dir = os.path.join(root, 'bounding_box_test')
        else:
            raise ValueError(f"Invalid subset: {subset}")
        
        # Load image paths and labels
        self.img_paths = []
        self.pids = []  # Person IDs
        self.camids = []  # Camera IDs
        
        self._load_data()
        
        # Get unique person IDs
        self.unique_pids = sorted(list(set(self.pids)))
        self.pid_to_label = {pid: label for label, pid in enumerate(self.unique_pids)}
        
        print(f"DukeMTMC-reID {subset}: {len(self.img_paths)} images, {len(self.unique_pids)} identities")
    
    def _load_data(self):
        """Load image paths and extract person IDs and camera IDs"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Directory not found: {self.data_dir}")
        
        pattern = re.compile(r'([-\d]+)_c(\d)')
        
        for img_name in sorted(os.listdir(self.data_dir)):
            if not img_name.endswith('.jpg'):
                continue
            
            # Parse filename
            match = pattern.search(img_name)
            if match:
                pid = int(match.group(1))
                camid = int(match.group(2))
                
                # Skip junk images (pid == -1 or pid == 0)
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
        pid = self.pids[idx]
        camid = self.camids[idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform is not None:
            img = self.transform(img)
        
        # Map person ID to label
        label = self.pid_to_label[pid]
        
        return img, label, camid, img_path


def collate_fn_reid(batch):
    """
    Custom collate function for ReID datasets
    
    Args:
        batch: List of tuples (img, label, camid, img_path)
    
    Returns:
        imgs (Tensor): Batch of images [B, C, H, W]
        labels (Tensor): Batch of labels [B]
        camids (Tensor): Batch of camera IDs [B]
        img_paths (list): List of image paths
    """
    imgs, labels, camids, img_paths = zip(*batch)
    
    imgs = torch.stack(imgs, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    camids = torch.tensor(camids, dtype=torch.long)
    
    return imgs, labels, camids, img_paths
