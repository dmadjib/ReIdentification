import scipy.io
import numpy as np

_MAT_COLS = [
    "image_index", "gender", "hair", "up", "down", "clothes",
    "hat", "backpack", "bag", "handbag", "age",
    "upblack","upwhite","upred","uppurple","upyellow","upgray","upblue","upgreen",
    "downblack","downwhite","downpink","downpurple","downyellow","downgray","downblue","downgreen","downbrown",
]
_UP_COLOR = _MAT_COLS[11:19]
_DOWN_COLOR = _MAT_COLS[19:28]

def load_market1501_attributes(attr_mat_path, split="train"):
    """Charge les attributs Market-1501 depuis le .mat officiel. Retourne {pid: {attributs}}."""
    def _s1d(a):
        a = np.array(a).squeeze()
        if a.dtype == object:
            return np.array([int(np.squeeze(np.array(v))) for v in a.reshape(-1)], dtype=np.int64)
        if a.ndim == 0: return np.array([int(a)], dtype=np.int64)
        return a.astype(np.int64).reshape(-1)
    def _bin(x): return 0 if x == 1 else 1 if x == 2 else 0
    def _cls(x, k): return 0 if x < 1 else k-1 if x > k else x-1
    def _onehot(flags): return int(np.argmax([_bin(int(v)) for v in flags]))

    d = scipy.io.loadmat(attr_mat_path)["market_attribute"].reshape(-1)[0][split].reshape(-1)[0]
    N = _s1d(d["image_index"]).shape[0]
    mat = np.stack([_s1d(d[c]) for c in _MAT_COLS], axis=1)
    if mat.shape[1] != len(_MAT_COLS):
        raise ValueError(f"Expected {len(_MAT_COLS)} columns, got {mat.shape[1]}. Shape={mat.shape}")
    id2t = {}
    for row in mat:
        rec = dict(zip(_MAT_COLS, [int(x) for x in row]))
        pid = int(rec["image_index"])
        id2t[pid] = {
            "gender":_bin(rec["gender"]), "hair":_bin(rec["hair"]), "sleeve":_bin(rec["up"]),
            "down_length":_bin(rec["down"]), "lower_type":_bin(rec["clothes"]), "hat":_bin(rec["hat"]),
            "backpack":_bin(rec["backpack"]), "bag":_bin(rec["bag"]), "handbag":_bin(rec["handbag"]),
            "age":_cls(rec["age"],4),
            "upper_color":_onehot([rec[c] for c in _UP_COLOR]),
            "lower_color":_onehot([rec[c] for c in _DOWN_COLOR]),
        }
    return id2t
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


def get_transforms(training=True, height=384, width=128):
    """Get transforms for ReID training/testing.
    
    Uses best practices from 'Bag of Tricks for ReID' paper:
    - Random Horizontal Flip
    - Random Cropping with padding
    - Random Erasing (critical for ReID)
    - Color Jitter
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    normalize = T.Normalize(mean=mean, std=std)
    
    if training:
        transform_list = [
            T.Resize((height, width), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
        ]
        
        # Random crop with padding (Bag of Tricks)
        pad = 10
        transform_list.extend([
            T.Pad(pad),
            T.RandomCrop((height, width))
        ])
        
        # Color augmentation
        transform_list.append(
            T.ColorJitter(brightness=0.2, contrast=0.15, saturation=0.1, hue=0.05)
        )

        transform_list.extend([
            T.ToTensor(),
            normalize,
            # Random Erasing - critical for ReID (Bag of Tricks)
            T.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3), value='random'),
        ])
        
        return T.Compose(transform_list)
    else:
        return T.Compose([
            T.Resize((height, width), interpolation=T.InterpolationMode.BICUBIC),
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
        # On tente de lire l'image, sinon on saute à l'exemple suivant valide
        max_attempts = len(self.img_paths)
        attempts = 0
        while attempts < max_attempts:
            img_path = self.img_paths[idx]
            camid = self.camids[idx]
            try:
                img = Image.open(img_path).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                label = self.pid_to_label[self.pids[idx]]
                return img, label, camid, img_path
            except Exception as e:
                print(f"[Dataset Warning] Impossible de lire {img_path}: {e}. On saute à l'exemple suivant.")
                idx = (idx + 1) % len(self.img_paths)
                attempts += 1
        raise RuntimeError("Aucune image valide trouvée dans le dataset.")


class Market1501Dataset(ReIDDataset):
    dataset_name = "Market-1501"
    def __init__(self, root, subset="train", transform=None, attr_mat_path=None, attr_split="train"):
        super().__init__(root, subset, transform)
        self.attr_mat_path = attr_mat_path
        self.attr_split = attr_split
        self.pid_to_attrs = None
        if attr_mat_path is not None and os.path.exists(attr_mat_path):
            self.pid_to_attrs = load_market1501_attributes(attr_mat_path, split=attr_split)

    def __getitem__(self, idx):
        img, label, camid, img_path = super().__getitem__(idx)
        pid = self.pids[idx]
        # Attributs par défaut (zéros) si absents
        if self.pid_to_attrs is not None and pid in self.pid_to_attrs:
            attrs = self.pid_to_attrs[pid]
        elif self.pid_to_attrs is not None:
            # 9 binaires + 3 multi-classes (valeurs 0)
            attrs = {
                'gender': 0, 'hair': 0, 'sleeve': 0, 'down_length': 0, 'lower_type': 0,
                'hat': 0, 'backpack': 0, 'bag': 0, 'handbag': 0,
                'age': 0, 'upper_color': 0, 'lower_color': 0
            }
        else:
            attrs = None
        return img, label, camid, img_path, attrs


class DukeMTMCDataset(ReIDDataset):
    dataset_name = "DukeMTMC-reID"


def download_datasets():
    """Download and extract required datasets"""
    os.makedirs("datasets", exist_ok=True)
    # Téléchargement automatique des fichiers .mat demandés
    import urllib.request
    def download_if_missing(url, dest):
        if not os.path.exists(dest):
            print(f"Téléchargement de {url} vers {dest}...")
            urllib.request.urlretrieve(url, dest)
        else:
            print(f"Fichier déjà présent : {dest}")

    # Market-1501
    download_if_missing(
        "https://github.com/vana77/Market-1501_Attribute/raw/master/gallery_market.mat",
        "datasets/gallery_market.mat"
    )
    download_if_missing(
        "https://github.com/vana77/Market-1501_Attribute/raw/master/market_attribute.mat",
        "datasets/market_attribute.mat"
    )

    # DukeMTMC
    download_if_missing(
        "https://github.com/vana77/DukeMTMC-attribute/raw/master/duke_attribute.mat",
        "datasets/duke_attribute.mat"
    )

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

    # Market-1501 Attribute annotations
    market_attr_url = "https://github.com/vana77/Market-1501_Attribute/raw/master/market_attribute.mat"
    market_attr_path = "datasets/market_attribute.mat"
    if not os.path.exists(market_attr_path):
        gdown.cached_download(url=market_attr_url, path=market_attr_path)

    # DukeMTMC Attribute annotations
    duke_attr_url = "https://github.com/vana77/DukeMTMC-attribute/raw/master/duke_attribute.mat"
    duke_attr_path = "datasets/duke_attribute.mat"
    if not os.path.exists(duke_attr_path):
        gdown.cached_download(url=duke_attr_url, path=duke_attr_path)


def load_dataset(dataset_name, data_dir, train_transform=None, test_transform=None, **kwargs):
    """
    Charge et split le dataset. kwargs sont passés au constructeur du dataset (ex: attr_mat_path, attr_split).
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # Select dataset class
    if dataset_name == "Market-1501":
        dataset_cls = Market1501Dataset
    elif dataset_name == "DukeMTMC-reID":
        dataset_cls = DukeMTMCDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Must be 'Market-1501' or 'DukeMTMC-reID'")

    # Pass kwargs to dataset constructors (for attributes, etc)
    full_train_dataset = dataset_cls(root=data_dir, subset='train', transform=train_transform, **kwargs)
    full_val_dataset = dataset_cls(root=data_dir, subset='train', transform=test_transform, **kwargs)
    gallery_dataset = dataset_cls(root=data_dir, subset='gallery', transform=test_transform, **kwargs)
    query_dataset = dataset_cls(root=data_dir, subset='query', transform=test_transform, **kwargs)

    # Create validation split from training set (10% of training)
    num_train = len(full_train_dataset)
    num_val = int(0.1 * num_train)

    torch.manual_seed(42)
    indices = torch.randperm(num_train).tolist()
    train_indices = indices[num_val:]
    val_indices = indices[:num_val]

    train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)

    return train_dataset, val_dataset, gallery_dataset, query_dataset

