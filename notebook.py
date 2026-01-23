#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import torch
import gdown 
import torchvision


# In[ ]:


torch.cuda.is_available()


# In[ ]:


os.makedirs("datasets", exist_ok=True)

# Market-1501
market_fileid = "0B8-rUzbwVRk0c054eEozWG9COHM"
market_path = "datasets/market1501.zip"
gdown.cached_download(url=f"https://drive.google.com/uc?id={market_fileid}", path=market_path, postprocess=gdown.extractall)

# DukeMTMC-reID
duke_fileid = "1jjE85dRCMOgRtvJ5RQV9-Afs-2_5dY3O"
market_path = "datasets/dukemtmc-reid.zip"
gdown.cached_download(url=f"https://drive.google.com/uc?id={duke_fileid}", path=market_path, postprocess=gdown.extractall)

# PETA
peta_images_fileid = "1tee-eNyo9jXY7OY1Aa6bFmHCLVb3ajS9"
peta_images_path = "datasets/peta.zip"
peta_labels_fileid = "1zzdhzDa41DKcoAhyD7ZydrxjBwAPbIWG"
peta_labels_path = "datasets/peta_labels.mat"
gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_images_fileid}", path=peta_images_path, postprocess=gdown.extractall)
gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_labels_fileid}", path=peta_labels_path)


# # Entraînement APN
# 
# Configuration: 60 époques, batch 64, LR 3.5e-4 avec decay à 40.
# 

# In[ ]:


import sys
import importlib
from pathlib import Path

project_root = Path.cwd().resolve()
apn_root = project_root / 'APN'
sys.path.insert(0, str(apn_root))

if 'utils.evaluation' in sys.modules:
    importlib.reload(sys.modules['utils.evaluation'])

from models import build_apn_model
from models.losses import APNLoss
from models.config import APNConfig
from utils import get_train_transform, get_test_transform, extract_features_batch, evaluate_ranking
from utils.datasets import Market1501Dataset, collate_fn_reid
from utils.evaluation import compute_distance_matrix
from torch.utils.data import DataLoader


# In[15]:


config = APNConfig()
config.display()


# In[16]:


dataset_root = 'datasets/Market-1501-v15.09.15'

train_transform = get_train_transform(height=256, width=128)
test_transform = get_test_transform(height=256, width=128)

train_dataset = Market1501Dataset(dataset_root, subset='train', transform=train_transform)
query_dataset = Market1501Dataset(dataset_root, subset='query', transform=test_transform)
gallery_dataset = Market1501Dataset(dataset_root, subset='gallery', transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn_reid)  # num_workers=0 pour éviter les problèmes
query_loader = DataLoader(query_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn_reid)
gallery_loader = DataLoader(gallery_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn_reid)


# In[17]:


from train import APNTrainer

num_classes = len(train_dataset.unique_pids)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainer = APNTrainer(num_classes=num_classes, config=config)
print(f"\nTrainer initialisé avec {num_classes} classes")


# In[18]:


trainer.train(train_loader, query_loader, gallery_loader)


# ## Évaluation
# 

# In[19]:


# Charger le meilleur modèle et évaluer
import os
best_model_path = os.path.join(config.SAVE_DIR, 'best_model.pth')
if os.path.exists(best_model_path):
    trainer.load_checkpoint(best_model_path)
    print("\nÉvaluation finale avec le meilleur modèle:")
    metrics = trainer.evaluate(query_loader, gallery_loader)
    
    print(f"\nRésultats finaux:")
    print(f"Rank-1:  {metrics['Rank-1']*100:.2f}%")
    print(f"Rank-5:  {metrics['Rank-5']*100:.2f}%")
    print(f"Rank-10: {metrics['Rank-10']*100:.2f}%")
    print(f"mAP:     {metrics['mAP']*100:.2f}%")
else:
    print(f"Aucun checkpoint trouvé à {best_model_path}")


# In[20]:


# Sauvegarder le modèle final
trainer.save_checkpoint('apn_market1501_final.pth')
print(f"Modèle final sauvegardé dans {config.SAVE_DIR}")