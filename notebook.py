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
config.BATCH_SIZE = 16  # Reduced from 64 to 16 for low GPU memory
config.NUM_EPOCHS = 60
config.LEARNING_RATE = 0.0002
config.WEIGHT_DECAY = 5e-4
config.STEP_SIZE = 40
config.GAMMA = 0.1
config.USE_TRIPLET_LOSS = True
config.TRIPLET_MARGIN = 0.3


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


num_classes = len(train_dataset.unique_pids)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = build_apn_model(
    num_classes=num_classes,
    num_parts=config.NUM_PARTS,
    feature_dim=config.FEATURE_DIM,
    pretrained=config.PRETRAINED,
    use_checkpoint=True  # Enable gradient checkpointing to save memory
)
model = model.to(device)


# In[18]:


import torch.optim as optim

criterion = APNLoss(
    num_parts=config.NUM_PARTS,
    use_triplet=True,
    triplet_margin=0.3,
    triplet_weight=1.0
)

params = []
for key, value in model.named_parameters():
    if not value.requires_grad:
        continue
    lr = config.LEARNING_RATE
    weight_decay = config.WEIGHT_DECAY
    if "bias" in key:
        weight_decay = 0.0
    params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

optimizer = optim.Adam(params)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40], gamma=config.GAMMA)


# In[ ]:


import time

best_acc = 0.0

# Gradient accumulation for simulating larger batch size
accumulation_steps = 4  # Effective batch size = 16 * 4 = 64

# Enable mixed precision training for memory efficiency
scaler = torch.cuda.amp.GradScaler()

for epoch in range(config.NUM_EPOCHS):
    epoch_start = time.time()
    model.train()

    total_loss = 0.0
    correct_global = 0
    correct_parts = [0] * config.NUM_PARTS
    total_samples = 0

    optimizer.zero_grad()

    for batch_idx, (images, labels, camids, img_paths) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # Mixed precision forward pass
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss_dict = criterion(outputs, labels)
            loss = loss_dict['total'] / accumulation_steps  # Normalize loss for accumulation

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()

        # Only update weights every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # Clear cache periodically
            if (batch_idx + 1) % (accumulation_steps * 10) == 0:
                torch.cuda.empty_cache()

        batch_size = images.size(0)
        total_samples += batch_size

        # Calculate accuracy using part logits (average across all parts)
        with torch.no_grad():
            if 'part_logits' in outputs:
                for i, part_logits in enumerate(outputs['part_logits']):
                    _, predicted = part_logits.max(1)
                    correct_parts[i] += predicted.eq(labels).sum().item()

                # Use first part for global accuracy tracking
                avg_logits = torch.stack(outputs['part_logits'], dim=0).mean(0)
                _, predicted = avg_logits.max(1)
                correct_global += predicted.eq(labels).sum().item()

        total_loss += loss.item() * accumulation_steps  # Denormalize for display

        if (batch_idx + 1) % 50 == 0:
            print(f"[{epoch+1}/{config.NUM_EPOCHS}] [{batch_idx + 1}/{len(train_loader)}] "
                  f"Loss: {loss.item() * accumulation_steps:.4f} "
                  f"Train-ID-Acc (avg parts): {correct_global / total_samples:.4f}")

    scheduler.step()

    global_acc = 100. * correct_global / total_samples
    avg_part_acc = sum([100. * c / total_samples for c in correct_parts]) / config.NUM_PARTS

    print(f"Epoch {epoch + 1}: Loss={total_loss/len(train_loader):.4f} "
          f"Acc={global_acc:.2f}% PartAcc={avg_part_acc:.2f}% "
          f"Time={time.time()-epoch_start:.1f}s LR={scheduler.get_last_lr()[0]:.6f}")

    if global_acc > best_acc:
        best_acc = global_acc
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'accuracy': global_acc,
            'config': config
        }, 'checkpoints/apn_market1501_best.pth')

    if (epoch + 1) % 5 == 0:
        model.eval()
        torch.cuda.empty_cache()  # Clear cache before evaluation
        with torch.no_grad():
            query_features, query_labels, query_cams = extract_features_batch(model, query_loader, device)
            gallery_features, gallery_labels, gallery_cams = extract_features_batch(model, gallery_loader, device)
            dist_matrix = compute_distance_matrix(query_features, gallery_features, metric='euclidean')
            metrics = evaluate_ranking(dist_matrix, query_labels.numpy(), gallery_labels.numpy(), query_cams.numpy(), gallery_cams.numpy())
            print(f"==> Eval: Rank-1={metrics['Rank-1']*100:.2f}% mAP={metrics['mAP']*100:.2f}%\n")
        model.train()

print(f"Terminé - Meilleure accuracy: {best_acc:.2f}%")


# ## Évaluation
# 

# In[ ]:


checkpoint = torch.load('checkpoints/apn_market1501_best.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

query_features, query_labels, query_cams = extract_features_batch(model, query_loader, device)
gallery_features, gallery_labels, gallery_cams = extract_features_batch(model, gallery_loader, device)

dist_matrix = compute_distance_matrix(query_features, gallery_features, metric='euclidean')
metrics = evaluate_ranking(dist_matrix, query_labels.numpy(), gallery_labels.numpy(), query_cams.numpy(), gallery_cams.numpy())

print(f"Rank-1:  {metrics['Rank-1']*100:.2f}%")
print(f"Rank-5:  {metrics['Rank-5']*100:.2f}%")
print(f"Rank-10: {metrics['Rank-10']*100:.2f}%")
print(f"mAP:     {metrics['mAP']*100:.2f}%")


# In[ ]:


import os
os.makedirs('checkpoints', exist_ok=True)
torch.save({'epoch': config.NUM_EPOCHS, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'config': config}, 'checkpoints/apn_market1501_final.pth')


# ## Entrainement IQA

# In[ ]:


# Import de mediapipe pose lite
import mediapipe as mp
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Initialisation de MediaPipe Pose avec le modèle lite
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Créer l'instance de Pose avec le modèle lite (model_complexity=0)
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=0,  # 0 = lite, 1 = full, 2 = heavy
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("MediaPipe Pose Lite initialisé avec succès")


# In[ ]:


# Définition des groupes de landmarks pour chaque partie du corps
# MediaPipe Pose a 33 landmarks (0-32)

FACE_LANDMARKS = list(range(11))  # Visage et tête
TORSO_LANDMARKS = [11, 12, 23, 24]  # Épaules et hanches
LEFT_ARM_LANDMARKS = list(range(11, 22, 2))  # Épaule gauche au poignet gauche
RIGHT_ARM_LANDMARKS = list(range(12, 23, 2))  # Épaule droite au poignet droit
LEFT_LEG_LANDMARKS = list(range(23, 32, 2))  # Hanche gauche au pied gauche
RIGHT_LEG_LANDMARKS = list(range(24, 33, 2))  # Hanche droite au pied droit

# Définition des landmarks du côté gauche et droit pour les coordonnées Z
LEFT_SIDE_LANDMARKS = list(range(11, 32, 2))
RIGHT_SIDE_LANDMARKS = list(range(12, 33, 2))


# In[ ]:


def compute_body_part_score(landmarks, landmark_indices):
    """
    Calcule un score combinant visibilité et présence pour un groupe de landmarks.

    Args:
        landmarks: Liste des landmarks de MediaPipe
        landmark_indices: Liste des indices des landmarks à considérer

    Returns:
        float: Score entre 0 et 1 (1 = tous les points présents et visibles)
    """
    if landmarks is None:
        return 0.0

    scores = []
    for idx in landmark_indices:
        if idx < len(landmarks):
            landmark = landmarks[idx]
            # Récupérer presence et visibility
            # presence: probabilité que le point soit dans le cadre de l'image
            # visibility: probabilité que le point soit visible (non occulté)
            presence = landmark.presence if hasattr(landmark, 'presence') else 0.0
            visibility = landmark.visibility if hasattr(landmark, 'visibility') else 0.0

            # Pour la qualité ReID, on veut que le point soit présent ET visible
            # On utilise le minimum (approche conservatrice) car les deux doivent être bons
            # Alternatives possibles: produit (presence * visibility) ou max() si on veut être optimiste
            score = min(presence, visibility)
            scores.append(score)

    # Moyenne des scores (0 si aucun point)
    return np.mean(scores) if scores else 0.0


def compute_z_score(landmarks, landmark_indices):
    """
    Calcule un score basé sur les coordonnées Z (profondeur) d'un côté du corps.

    La coordonnée Z dans MediaPipe représente la distance relative au plan des hanches :
    - Valeurs négatives : entre les hanches et la caméra (plus proche)
    - Valeurs positives : derrière les hanches (plus loin)
    - Z n'est pas métrique mais relatif (échelle similaire à X et Y)

    Pour la qualité ReID, on évalue la cohérence des points (faible variance = bonne pose frontale/dorsale)

    Args:
        landmarks: Liste des landmarks de MediaPipe
        landmark_indices: Liste des indices des landmarks à considérer

    Returns:
        float: Score entre 0 et 1 basé sur la cohérence des profondeurs (1 = bonne cohérence)
    """
    if landmarks is None:
        return 0.0

    z_coords = []
    for idx in landmark_indices:
        if idx < len(landmarks):
            landmark = landmarks[idx]
            if hasattr(landmark, 'z'):
                z_coords.append(landmark.z)

    if not z_coords:
        return 0.0

    # Pour la qualité ReID, on veut une faible variance des Z (pose frontale/dorsale)
    # Une variance élevée = pose de profil ou incohérente
    z_array = np.array(z_coords)
    z_std = np.std(z_array)

    # Normaliser le score : faible écart-type = bon score
    # Écart-type typique : 0 à 0.5 environ (basé sur l'échelle des pixels)
    # On inverse pour avoir 1 = bonne cohérence, 0 = mauvaise cohérence
    score = np.exp(-z_std * 2)  # Fonction exponentielle décroissante

    return float(np.clip(score, 0, 1))


def extract_pose_features(image_path):
    """
    Extrait les features de pose d'une image pour l'IQA.

    Args:
        image_path: Chemin vers l'image

    Returns:
        numpy.array: Vecteur de 8 features de pose
    """
    # Lire l'image
    image = cv2.imread(image_path)
    if image is None:
        return np.zeros(8)

    # Convertir en RGB pour MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Détecter les poses
    results = pose.process(image_rgb)

    if results.pose_landmarks is None:
        # Aucune pose détectée, retourner des zéros
        return np.zeros(8)

    landmarks = results.pose_landmarks.landmark

    # Calculer les scores pour chaque partie du corps
    face_score = compute_body_part_score(landmarks, FACE_LANDMARKS)
    torso_score = compute_body_part_score(landmarks, TORSO_LANDMARKS)
    left_arm_score = compute_body_part_score(landmarks, LEFT_ARM_LANDMARKS)
    right_arm_score = compute_body_part_score(landmarks, RIGHT_ARM_LANDMARKS)
    left_leg_score = compute_body_part_score(landmarks, LEFT_LEG_LANDMARKS)
    right_leg_score = compute_body_part_score(landmarks, RIGHT_LEG_LANDMARKS)

    # Calculer les scores Z pour les côtés
    left_z_score = compute_z_score(landmarks, LEFT_SIDE_LANDMARKS)
    right_z_score = compute_z_score(landmarks, RIGHT_SIDE_LANDMARKS)

    # Retourner le vecteur de features
    return np.array([
        face_score,
        torso_score,
        left_arm_score,
        right_arm_score,
        left_leg_score,
        right_leg_score,
        left_z_score,
        right_z_score
    ])

print("Fonctions d'extraction de features de pose définies")


# ## Définition du modèle MLP pour l'IQA

# In[ ]:


class ImageQualityMLP(nn.Module):
    """
    MLP pour prédire le score de qualité d'une image pour la ReID.

    Entrées (11 features):
        - Score de luminosité (placeholder)
        - Score de flou (placeholder)
        - Score de résolution (placeholder)
        - Score visibilité/présence visage
        - Score visibilité/présence torse
        - Score visibilité/présence bras gauche
        - Score visibilité/présence bras droit
        - Score visibilité/présence jambe gauche
        - Score visibilité/présence jambe droite
        - Score coordonnées Z côté gauche
        - Score coordonnées Z côté droit

    Sortie:
        - Score de qualité entre 0 et 1 (1 = excellente qualité pour ReID)
    """

    def __init__(self, input_dim=11, hidden_dims=[64, 32, 16], dropout=0.3):
        """
        Args:
            input_dim: Dimension des features en entrée (11)
            hidden_dims: Liste des dimensions des couches cachées
            dropout: Taux de dropout pour la régularisation
        """
        super(ImageQualityMLP, self).__init__()

        self.input_dim = input_dim

        # Construction des couches
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Couche de sortie (score de qualité entre 0 et 1)
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Tensor de shape (batch_size, 11)

        Returns:
            Tensor de shape (batch_size, 1) avec les scores de qualité
        """
        return self.network(x)

    def predict_quality(self, features):
        """
        Prédit le score de qualité pour un vecteur de features.

        Args:
            features: numpy array ou tensor de shape (11,) ou (batch_size, 11)

        Returns:
            float ou numpy array: Score(s) de qualité entre 0 et 1
        """
        self.eval()
        with torch.no_grad():
            if isinstance(features, np.ndarray):
                features = torch.FloatTensor(features)

            if features.dim() == 1:
                features = features.unsqueeze(0)

            scores = self.forward(features)
            scores = scores.squeeze().cpu().numpy()

        return scores


# Initialiser le modèle
model = ImageQualityMLP(
    input_dim=11,
    hidden_dims=[64, 32, 16],
    dropout=0.3
)

print(f"Modèle IQA MLP créé avec succès")
print(f"  - Entrées: {model.input_dim} features")
print(f"  - Sortie: 1 score de qualité")
print(f"  - Architecture: {model}")
print(f"\nNombre total de paramètres: {sum(p.numel() for p in model.parameters())}")


# In[ ]:


def extract_all_features(image_path):
    """
    Extrait toutes les features (11) pour une image.

    Args:
        image_path: Chemin vers l'image

    Returns:
        numpy.array: Vecteur de 11 features
    """
    # Features de pose (8 features)
    pose_features = extract_pose_features(image_path)

    # Placeholders pour les features d'image (3 features)
    # TODO: Implémenter plus tard
    brightness_score = 0.5  # Placeholder
    blur_score = 0.5        # Placeholder
    resolution_score = 0.5  # Placeholder

    # Concaténer toutes les features
    all_features = np.concatenate([
        [brightness_score, blur_score, resolution_score],
        pose_features
    ])

    return all_features

