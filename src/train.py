"""
Training functions for Global ReID Network (MSPA implementation)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import time
import os

from .model import GlobalReIDNetwork
from .iqa import get_iqa

def train_model(
    model,
    train_loader,
    num_epochs_branches=50,
    num_epochs_fusion=50,
    lr=0.0003,
    device="cuda"
):
    # --- PHASE 1 : Entraînement des branches (Apparence + Attributs) ---
    print(">>> Phase 1 : Entraînement des branches APN et APAN...")
    
    # On s'assure que tout est entraînable
    for param in model.parameters():
        param.requires_grad = True
        
    optimizer_phase1 = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(num_epochs_branches):
        model.train()
        for images, pids, attrs, _ in train_loader:
            images, pids, attrs = images.to(device), pids.to(device), attrs.to(device).float()
            
            optimizer_phase1.zero_grad()
            # On ne s'intéresse qu'aux sorties des branches
            logits_id, logits_attr, _, _ = model(images) 
            
            loss = nn.CrossEntropyLoss()(logits_id, pids) + nn.BCEWithLogitsLoss()(logits_attr, attrs)
            loss.backward()
            optimizer_phase1.step()

    # --- TRANSITION : On freeze les branches ---
    print(">>> Transition : Gel des branches et dégel du bloc de fusion...")
    
    # On freeze tout le modèle...
    for param in model.parameters():
        param.requires_grad = False
        
    # ...sauf le bloc de fusion, le FC final et le module d'interprétabilité (alpha)
    for param in model.fusion_block.parameters():
        param.requires_grad = True
    for param in model.classifier_final.parameters():
        param.requires_grad = True
    for param in model.interpretability_gate.parameters(): # Ta fonction qui définit alpha
        param.requires_grad = True

    # Nouvel optimizer qui ne gère QUE les paramètres dégelés
    optimizer_phase2 = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # --- PHASE 2 : Entraînement du bloc de fusion ---
    print(">>> Phase 2 : Entraînement exclusif du bloc de Fusion et FC...")
    
    for epoch in range(num_epochs_fusion):
        model.train()
        for images, pids, _, _ in train_loader:
            images, pids = images.to(device), pids.to(device)
            
            # Calcul IQA (ton score pour alpha)
            iqa_scores = get_iqa(images).to(device) 

            optimizer_phase2.zero_grad()
            
            # Ici, les branches sont en mode 'eval' (poids fixes) mais le forward passe quand même
            with torch.no_grad():
                # On extrait les caractéristiques des branches sans calculer de gradients pour elles
                v_app = model.appearance_branch(images)
                v_att = model.attribute_branch(images)

            # Seule cette partie sera mise à jour
            logits_global, features_fused = model.forward_fusion(v_app, v_att, iqa_scores)
            
            # Loss basée uniquement sur la performance de la fusion
            loss_final = nn.CrossEntropyLoss()(logits_global, pids) 
            # + Triplet Loss optionnelle sur features_fused
            
            loss_final.backward()
            optimizer_phase2.step()

    return model
