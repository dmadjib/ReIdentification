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
    save_dir="checkpoints",
    device="cuda"
):
    os.makedirs(save_dir, exist_ok=True)
    
    # --- PHASE 1 : Entraînement des branches (Apparence + Attributs) ---
    print(f">>> Phase 1 : Entraînement des branches APN et APAN pendant {num_epochs_branches} époques...")
    
    # On s'assure que tout est entraînable
    for param in model.parameters():
        param.requires_grad = True
        
    optimizer_phase1 = optim.Adam(model.parameters(), lr=lr)
    criterion_id = nn.CrossEntropyLoss()
    # criterion_attr = nn.BCEWithLogitsLoss() # Use if attributes are available
    
    num_batches = len(train_loader)
    for epoch in range(num_epochs_branches):
        model.train()
        running_loss = 0.0
        for i, (images, pids, _, _) in enumerate(train_loader): # Assuming img, label, camid, path
            images, pids = images.to(device), pids.to(device)
            # Contrôle des labels
            if (pids.min() < 0) or (pids.max() >= model.apn.classifier[0].out_features):
                print(f"[ERREUR LABEL] min={pids.min().item()}, max={pids.max().item()}, n_classes={model.apn.classifier[0].out_features}")
                print(f"[ERREUR LABEL] pids tensor: {pids.cpu().numpy()} shape: {pids.shape}")
            optimizer_phase1.zero_grad()
            # On ne s'intéresse qu'aux sorties des branches (Phase 1 return 4 values when iqa is None)
            logits_apn, logits_apan, _, _ = model(images)
            # Debug shapes
            import sys
            print(f"[DEBUG] logits_apn shapes: {[l.shape for l in logits_apn]}", flush=True)
            print(f"[DEBUG] logits_apan shape: {logits_apan.shape}", flush=True)
            print(f"[DEBUG] pids shape: {pids.shape}, max pid: {pids.max().item()}, min pid: {pids.min().item()}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            # CONSEIL DEBUG : Pour obtenir un traceback précis, relancez avec :
            # CUDA_LAUNCH_BLOCKING=1 python main.py
            # Loss APN (ID)
            loss_apn = sum([criterion_id(l, pids) for l in logits_apn]) / len(logits_apn)
            # Loss APAN (Placeholder ID if no attrs, otherwise attr loss)
            loss_apan = criterion_id(logits_apan, pids)
            loss = loss_apn + loss_apan
            loss.backward()
            optimizer_phase1.step()
            running_loss += loss.item()
            if (i + 1) % 50 == 0:
                print(f"  [Phase 1] Epoch {epoch+1}, Batch {i+1}/{num_batches}, Loss: {loss.item():.4f}")

        print(f"Epoch {epoch+1}/{num_epochs_branches} Finished, Avg Loss: {running_loss/num_batches:.4f}")
        
        # Sauvegarde périodique des branches (tous les 5 époques)
        if (epoch + 1) % 5 == 0:
            apn_path = os.path.join(save_dir, f"apn_epoch_{epoch+1}.pth")
            apan_path = os.path.join(save_dir, f"apan_epoch_{epoch+1}.pth")
            print(f"Saving branches to {apn_path} and {apan_path}...")
            torch.save(model.apn.state_dict(), apn_path)
            torch.save(model.apan.state_dict(), apan_path)

    # --- TRANSITION : On freeze les branches ---
    print(">>> Transition : Gel des branches et dégel du bloc de fusion...")
    
    # On freeze tout le modèle...
    for param in model.parameters():
        param.requires_grad = False
        
    # ...sauf le bloc de fusion, le FC final
    for param in model.fusion.parameters():
        param.requires_grad = True
    for param in model.part_fc.parameters():
        param.requires_grad = True
    for param in model.classifier_global.parameters():
        param.requires_grad = True

    # Nouvel optimizer qui ne gère QUE les paramètres dégelés
    optimizer_phase2 = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # --- PHASE 2 : Entraînement du bloc de fusion ---
    print(f">>> Phase 2 : Entraînement exclusif du bloc de Fusion et FC pendant {num_epochs_fusion} époques...")
    
    for epoch in range(num_epochs_fusion):
        model.train()
        running_loss = 0.0
        for i, (images, pids, _, _) in enumerate(train_loader):
            images, pids = images.to(device), pids.to(device)
            
            # Calcul IQA (ton score pour alpha)
            # Normalement on le calculerait par image
            # Ici on utilise un placeholder ou le score calculé précédemment
            iqa_scores = torch.full((images.size(0),), 0.7).to(device) # Simplified for demonstration

            optimizer_phase2.zero_grad()
            
            # Phase 2 forward
            _, _, logits_global, _ = model(images, iqa_score=iqa_scores)
            
            loss_final = criterion_id(logits_global, pids) 
            
            loss_final.backward()
            optimizer_phase2.step()
            running_loss += loss_final.item()

            if (i + 1) % 50 == 0:
                print(f"  [Phase 2] Epoch {epoch+1}, Batch {i+1}/{num_batches}, Loss: {loss_final.item():.4f}")
        
        print(f"Epoch {epoch+1}/{num_epochs_fusion} Finished, Avg Loss: {running_loss/num_batches:.4f}")

    # Sauvegarde finale de l'entièreté du modèle
    final_path = os.path.join(save_dir, "global_reid_final.pth")
    print(f"Saving final model to {final_path}...")
    torch.save({
        'model_state_dict': model.state_dict(),
    }, final_path)

    return model
