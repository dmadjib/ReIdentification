from typing import Dict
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
    # Import Mode12Loss et config attributs
    try:
        from .APAN.APAN_Final import Mode12Loss, BINARY_KEYS, MULTI_KEYS
    except Exception:
        Mode12Loss = None
        BINARY_KEYS = [
            "gender", "hair", "sleeve", "down_length", "lower_type",
            "hat", "backpack", "bag", "handbag"
        ]
        MULTI_KEYS = {"age": 4, "upper_color": 8, "lower_color": 9}

    criterion_attr = Mode12Loss() if Mode12Loss else None

    for epoch in range(num_epochs_branches):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            # Support (img, pid, camid, img_path, attrs) ou (img, pid, ...)
            if len(batch) == 5:
                images, pids, _, _, attrs = batch
            else:
                images, pids, _, _ = batch
                attrs = None
            images, pids = images.to(device), pids.to(device)
            optimizer_phase1.zero_grad()
            logits_apn, logits_apan, _, _ = model(images)
            # Loss APN (ID)
            loss_apn = sum([criterion_id(l, pids) for l in logits_apn]) / len(logits_apn)
            # Si attributs présents, loss attributs
            if attrs is not None and criterion_attr is not None:
                # Conversion attrs (list de dict) -> dict de tensors
                batch_attrs: Dict[str, list] = {k: [] for k in BINARY_KEYS}
                for k in MULTI_KEYS: batch_attrs[k] = []
                for a in attrs:
                    for k in batch_attrs:
                        batch_attrs[k].append(a[k] if a is not None else 0)
                # Stack et type
                attr_tensors = {}
                for k in BINARY_KEYS:
                    attr_tensors[k] = torch.tensor(batch_attrs[k], dtype=torch.float32, device=device)
                for k in MULTI_KEYS:
                    attr_tensors[k] = torch.tensor(batch_attrs[k], dtype=torch.long, device=device)
                # logits_apan doit être un dict (clé: nom attribut)
                outputs_attr = logits_apan if isinstance(logits_apan, dict) else {}
                if not outputs_attr:
                    # fallback: mapping à l'ancienne (si logits_apan est un tensor)
                    idx = 0
                    for k in BINARY_KEYS:
                        outputs_attr[k] = logits_apan[:, idx]
                        idx += 1
                    for k, ncls in MULTI_KEYS.items():
                        outputs_attr[k] = logits_apan[:, idx:idx+ncls]
                        idx += ncls
                loss_attr, _ = criterion_attr(outputs_attr, attr_tensors)
                loss = loss_apn + loss_attr
            else:
                loss = loss_apn
            loss.backward()
            optimizer_phase1.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs_branches} Finished, Avg Loss: {running_loss/num_batches:.4f}")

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
