
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os

from .model import GlobalReIDNetwork
from .iqa import get_iqa

def quick_eval(model, data_loader, device, phase_name="Eval"):
    model.eval()
    correct_apn = 0
    total_apn = 0
    correct_global = 0
    total_global = 0
    correct_attr_bin = 0
    total_attr_bin = 0
    correct_attr_multi = 0
    total_attr_multi = 0
    all_features = []
    all_labels = []
    all_losses = []
    criterion_id = nn.CrossEntropyLoss()
    # Import keys
    BINARY_KEYS = ["gender", "hair", "sleeve", "down_length", "lower_type", "hat", "backpack", "bag", "handbag"]
    MULTI_KEYS = {"age": 4, "upper_color": 8, "lower_color": 9}
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 5:
                images, pids, _, _, attrs = batch
            else:
                images, pids, _, _ = batch
                attrs = None
            images, pids = images.to(device), pids.to(device)
            iqa_scores = torch.full((images.size(0),), 0.7).to(device)
            logits_apn, logits_apan, logits_global, _ = model(images, iqa_score=iqa_scores)
            # APN accuracy (moyenne sur les branches)
            preds_apn = [l.argmax(dim=1) for l in logits_apn]
            correct_apn += sum([(pred == pids).sum().item() for pred in preds_apn]) / len(preds_apn)
            total_apn += pids.size(0)
            # Global accuracy
            pred_global = logits_global.argmax(dim=1)
            correct_global += (pred_global == pids).sum().item()
            total_global += pids.size(0)
            # APAN accuracy (si logits_apan est un dict)
            if isinstance(logits_apan, dict) and attrs is not None:
                # Préparer les cibles
                batch_attrs = {k: [] for k in BINARY_KEYS}
                for k in MULTI_KEYS: batch_attrs[k] = []
                for a in attrs:
                    if not isinstance(a, dict):
                        continue
                    for k in batch_attrs:
                        v = a.get(k, 0)
                        if isinstance(v, torch.Tensor):
                            if v.numel() == 1:
                                v = v.item()
                            else:
                                v = 0
                        if isinstance(v, (list, tuple, dict, str)):
                            v = 0
                        batch_attrs[k].append(v)
                # Binaires
                for k in BINARY_KEYS:
                    if k in logits_apan:
                        pred = (logits_apan[k] > 0).long().cpu().numpy()
                        target = np.array(batch_attrs[k])
                        if len(pred.shape) > 1:
                            pred = pred.squeeze()
                        if len(target.shape) > 1:
                            target = target.squeeze()
                        valid = (target == 0) | (target == 1)
                        correct_attr_bin += (pred[valid] == target[valid]).sum()
                        total_attr_bin += valid.sum()
                # Multi-classes
                for k, ncls in MULTI_KEYS.items():
                    if k in logits_apan:
                        pred = logits_apan[k].argmax(dim=1).cpu().numpy()
                        target = np.array(batch_attrs[k])
                        if len(pred.shape) > 1:
                            pred = pred.squeeze()
                        if len(target.shape) > 1:
                            target = target.squeeze()
                        valid = (target >= 0) & (target < ncls)
                        correct_attr_multi += (pred[valid] == target[valid]).sum()
                        total_attr_multi += valid.sum()
            # Pour mAP/rank1, on stocke features et labels
            all_features.append(logits_global.detach().cpu())
            all_labels.append(pids.detach().cpu())
            # Loss
            all_losses.append(criterion_id(logits_global, pids).item())
    # mAP/rank1 (sur logits, pas features, donc proxy)
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    # Rank-1
    _, pred = features.max(1)
    rank1 = (pred == labels).float().mean().item()
    # mAP (proxy: AP sur softmax)
    from sklearn.metrics import average_precision_score
    probs = torch.softmax(features, dim=1).numpy()
    y_true = np.eye(probs.shape[1])[labels.numpy()]
    try:
        mAP = average_precision_score(y_true, probs, average="macro")
    except Exception:
        mAP = 0.0
    acc_apn = correct_apn / total_apn if total_apn > 0 else 0.0
    acc_global = correct_global / total_global if total_global > 0 else 0.0
    acc_attr_bin = correct_attr_bin / total_attr_bin if total_attr_bin > 0 else 0.0
    acc_attr_multi = correct_attr_multi / total_attr_multi if total_attr_multi > 0 else 0.0
    avg_loss = np.mean(all_losses) if all_losses else 0.0
    print(f"[{phase_name}] Rank-1: {rank1:.2%} | mAP: {mAP:.2%} | APN Acc: {acc_apn:.2%} | Global Acc: {acc_global:.2%} | APAN Bin Acc: {acc_attr_bin:.2%} | APAN Multi Acc: {acc_attr_multi:.2%} | Loss: {avg_loss:.4f}")
    return rank1, mAP, acc_apn, acc_global, acc_attr_bin, acc_attr_multi, avg_loss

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

    # Évaluation rapide AVANT entraînement
    print(f"[Phase 1][Avant entraînement] Quick evaluation on train set:")
    quick_eval(model, train_loader, device, phase_name="Phase1-Start")

    # On s'assure que tout est entraînable
    for param in model.parameters():
        param.requires_grad = True

    optimizer_phase1 = optim.Adam(model.parameters(), lr=lr)
    criterion_id = nn.CrossEntropyLoss()
    # criterion_attr = nn.BCEWithLogitsLoss() # Use if attributes are available

    num_batches = len(train_loader)
    # Import Mode12Loss et config attributs
    Mode12Loss = None
    BINARY_KEYS = [
        "gender", "hair", "sleeve", "down_length", "lower_type",
        "hat", "backpack", "bag", "handbag"
    ]
    MULTI_KEYS = {"age": 4, "upper_color": 8, "lower_color": 9}
    criterion_attr = None

    for epoch in range(num_epochs_branches):
        model.train()
        running_loss = 0.0
        running_loss_apn = 0.0
        running_loss_attr = 0.0
        start_time = time.time()
        for batch_idx, batch in enumerate(train_loader):
            # Support (img, pid, camid, img_path, attrs) ou (img, pid, ...)
            if len(batch) == 5:
                images, pids, _, _, attrs = batch
            else:
                images, pids, _, _ = batch
                attrs = None
            images, pids = images.to(device), pids.to(device)
            optimizer_phase1.zero_grad()
            iqa_scores = torch.full((images.size(0),), 0.7).to(device)
            logits_apn, logits_apan, _, _ = model(images, iqa_score=iqa_scores)
            # Loss APN (ID)
            loss_apn = sum([criterion_id(l, pids) for l in logits_apn]) / len(logits_apn)
            loss_attr = torch.tensor(0.0, device=device)
            # Si attributs présents, loss attributs
            if attrs is not None and criterion_attr is not None:
                # Correction : s'assurer que attrs est une liste de dicts
                if isinstance(attrs, dict):
                    attrs = [attrs]
                elif isinstance(attrs, (list, tuple)):
                    # Si attrs est une liste de str (erreur), on ignore les attributs
                    if len(attrs) > 0 and isinstance(attrs[0], str):
                        attrs = None
                else:
                    attrs = None
                if attrs is not None:
                    batch_attrs: Dict[str, list] = {k: [] for k in BINARY_KEYS}
                    for k in MULTI_KEYS: batch_attrs[k] = []
                    for a in attrs:
                        if not isinstance(a, dict):
                            continue  # Ignore tout ce qui n'est pas un dict
                        for k in batch_attrs:
                            v = a.get(k, 0)
                            # Si v est déjà un tensor, on extrait le scalaire si possible
                            if isinstance(v, torch.Tensor):
                                if v.numel() == 1:
                                    v = v.item()
                                else:
                                    v = 0
                            # Si v est une séquence ou string, on prend 0
                            if isinstance(v, (list, tuple, dict, str)):
                                v = 0
                            batch_attrs[k].append(v)
                    # Stack et type
                    attr_tensors = {}
                    # Initialisation outputs_attr pour accès à la shape
                    outputs_attr = logits_apan if isinstance(logits_apan, dict) else {}
                    batch_size = len(attrs)
                    for k in BINARY_KEYS:
                        out_shape = None
                        if outputs_attr and k in outputs_attr:
                            out_shape = outputs_attr[k].shape[0]
                        else:
                            out_shape = batch_size
                        t = torch.tensor(batch_attrs[k], dtype=torch.float32, device=device)
                        # Si batch_attrs[k] est de longueur 1 et batch réel > 1, on duplique
                        if t.numel() == 1 and out_shape > 1:
                            t = t.repeat(out_shape)
                        if t.ndim > 1:
                            t = t.squeeze()
                        attr_tensors[k] = t
                    for k in MULTI_KEYS:
                        t = torch.tensor(batch_attrs[k], dtype=torch.long, device=device)
                        if t.ndim > 1:
                            t = t.squeeze()
                        attr_tensors[k] = t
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
            else:
                loss = loss_apn
            loss.backward()
            optimizer_phase1.step()
            running_loss += loss.item()
            running_loss_apn += loss_apn.item()
            running_loss_attr += loss_attr.item() if isinstance(loss_attr, torch.Tensor) else 0.0
            # Accuracy APN (moyenne sur les branches)
            preds_apn = [l.argmax(dim=1) for l in logits_apn]
            acc_apn = sum([(pred == pids).sum().item() for pred in preds_apn]) / (len(preds_apn) * pids.size(0))
            # Accuracy APAN (binaire et multi-classes)
            acc_attr_bin = 0.0
            acc_attr_multi = 0.0
            n_bin = 0
            n_multi = 0
            if isinstance(logits_apan, dict) and attrs is not None:
                batch_attrs = {k: [] for k in BINARY_KEYS}
                for k in MULTI_KEYS: batch_attrs[k] = []
                for a in attrs:
                    if not isinstance(a, dict):
                        continue
                    for k in batch_attrs:
                        v = a.get(k, 0)
                        if isinstance(v, torch.Tensor):
                            if v.numel() == 1:
                                v = v.item()
                            else:
                                v = 0
                        if isinstance(v, (list, tuple, dict, str)):
                            v = 0
                        batch_attrs[k].append(v)
                # Binaires
                for k in BINARY_KEYS:
                    if k in logits_apan:
                        pred = (logits_apan[k] > 0).long().cpu().numpy()
                        target = np.array(batch_attrs[k])
                        if len(pred.shape) > 1:
                            pred = pred.squeeze()
                        if len(target.shape) > 1:
                            target = target.squeeze()
                        valid = (target == 0) | (target == 1)
                        if valid.sum() > 0:
                            acc_attr_bin += (pred[valid] == target[valid]).sum()
                            n_bin += valid.sum()
                # Multi-classes
                for k, ncls in MULTI_KEYS.items():
                    if k in logits_apan:
                        pred = logits_apan[k].argmax(dim=1).cpu().numpy()
                        target = np.array(batch_attrs[k])
                        if len(pred.shape) > 1:
                            pred = pred.squeeze()
                        if len(target.shape) > 1:
                            target = target.squeeze()
                        valid = (target >= 0) & (target < ncls)
                        if valid.sum() > 0:
                            acc_attr_multi += (pred[valid] == target[valid]).sum()
                            n_multi += valid.sum()
                acc_attr_bin = acc_attr_bin / n_bin if n_bin > 0 else 0.0
                acc_attr_multi = acc_attr_multi / n_multi if n_multi > 0 else 0.0
            # Logs batchs : uniquement tous les 100 batchs
            if (batch_idx+1) % 100 == 0:
                print(f"[Phase 1][Epoch {epoch+1}/{num_epochs_branches}][Batch {batch_idx+1}/{num_batches}] Loss APN: {loss_apn.item():.4f} | Loss Attr: {loss_attr.item() if isinstance(loss_attr, torch.Tensor) else 0.0:.4f} | Loss Total: {loss.item():.4f} | Acc APN: {acc_apn:.2%} | Acc APAN Bin: {acc_attr_bin:.2%} | Acc APAN Multi: {acc_attr_multi:.2%}")
        epoch_time = time.time() - start_time
        print(f"[Phase 1][Epoch {epoch+1}/{num_epochs_branches}] Avg Loss: {running_loss/num_batches:.4f} | Avg APN: {running_loss_apn/num_batches:.4f} | Avg Attr: {running_loss_attr/num_batches:.4f} | Time: {epoch_time:.1f}s")
        # Sauvegarde périodique des branches (tous les 5 époques)
        if (epoch + 1) % 5 == 0:
            apn_path = os.path.join(save_dir, f"apn_epoch_{epoch+1}.pth")
            apan_path = os.path.join(save_dir, f"apan_epoch_{epoch+1}.pth")
            print(f"Saving branches to {apn_path} and {apan_path}...")
            torch.save(model.apn.state_dict(), apn_path)
            torch.save(model.apan.state_dict(), apan_path)
            # Évaluation rapide sur train_loader
            print(f"[Phase 1][Epoch {epoch+1}] Quick evaluation on train set:")
            quick_eval(model, train_loader, device, phase_name=f"Phase1-Epoch{epoch+1}")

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
    
    # Évaluation rapide AVANT entraînement phase 2
    print(f"[Phase 2][Avant entraînement] Quick evaluation on train set:")
    quick_eval(model, train_loader, device, phase_name="Phase2-Start")

    for epoch in range(num_epochs_fusion):
        model.train()
        running_loss = 0.0
        start_time = time.time()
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
            # Accuracy global
            pred_global = logits_global.argmax(dim=1)
            acc_global = (pred_global == pids).float().mean().item()
            # Logs batchs : uniquement tous les 100 batchs
            if (i+1) % 100 == 0:
                print(f"[Phase 2][Epoch {epoch+1}/{num_epochs_fusion}][Batch {i+1}/{num_batches}] Loss Global: {loss_final.item():.4f} | Acc Global: {acc_global:.2%}")
        epoch_time = time.time() - start_time
        print(f"[Phase 2][Epoch {epoch+1}/{num_epochs_fusion}] Avg Loss: {running_loss/num_batches:.4f} | Time: {epoch_time:.1f}s")
        # Évaluation rapide tous les 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"[Phase 2][Epoch {epoch+1}] Quick evaluation on train set:")
            quick_eval(model, train_loader, device, phase_name=f"Phase2-Epoch{epoch+1}")

    # Sauvegarde finale de l'entièreté du modèle
    final_path = os.path.join(save_dir, "global_reid_final.pth")
    print(f"Saving final model to {final_path}...")
    torch.save({
        'model_state_dict': model.state_dict(),
    }, final_path)

    return model
