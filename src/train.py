
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os

from .model import GlobalReIDNetwork
from .iqa import get_iqa


def _validate_targets_for_logits(logits: torch.Tensor, targets: torch.Tensor, name: str = "logits"):
    """Validate that `targets` are within [0, C-1] for logits with C classes.
    Raises a ValueError with diagnostics if an out-of-range index is found.
    Runs on CPU (inspects .cpu() copies) to avoid CUDA device-side asserts.
    """
    if targets.numel() == 0:
        return
    if logits.dim() < 2:
        return
    C = logits.size(1)
    t_cpu = targets.detach().cpu()
    if t_cpu.min() < 0 or t_cpu.max() >= C:
        # Collect a few offending examples for debugging
        bad_idx = ((t_cpu < 0) | (t_cpu >= C)).nonzero(as_tuple=False).squeeze().tolist()
        if isinstance(bad_idx, int):
            bad_idx = [bad_idx]
        bad_examples = [(int(i), int(t_cpu[i].item())) for i in bad_idx[:10]]
        raise ValueError(f"Target index out of range for {name}: num_classes={C}, "
                         f"target_min={int(t_cpu.min())}, target_max={int(t_cpu.max())}, "
                         f"bad_examples={bad_examples}")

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
            # Loss (validate targets on CPU to avoid CUDA device-side asserts)
            try:
                _validate_targets_for_logits(logits_global, pids, name="logits_global in quick_eval")
                all_losses.append(criterion_id(logits_global, pids).item())
            except Exception as e:
                print("[quick_eval] Failed to compute loss on batch:", e, flush=True)
                raise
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
    print(f"[{phase_name}] Rank-1: {rank1:.2%} | mAP: {mAP:.2%} | APN Acc: {acc_apn:.2%} | Global Acc: {acc_global:.2%} | APAN Bin Acc: {acc_attr_bin:.2%} | APAN Multi Acc: {acc_attr_multi:.2%} | Loss: {avg_loss:.4f}", flush=True)
    return rank1, mAP, acc_apn, acc_global, acc_attr_bin, acc_attr_multi, avg_loss

def train_model(
    model,
    train_loader,
    num_epochs_branches=50,
    num_epochs_fusion=50,
    lr=0.0003,
    save_dir="checkpoints",
    device="cuda",
    run_quick_eval: bool = False,
    skip_phase1: bool = False
):
    os.makedirs(save_dir, exist_ok=True)
    # Variables partagées par les deux phases (définies ici pour éviter UnboundLocalError
    # si on saute la phase 1)
    num_batches = len(train_loader)
    criterion_id = nn.CrossEntropyLoss()
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()
    criterion_ce = nn.CrossEntropyLoss()
    # Mode12Loss placeholder et criterion_attr (peuvent être configurés plus loin)
    Mode12Loss = None
    criterion_attr = None
    
    # Load IQA cache
    iqa_cache_path = "iqa_cache.npy"
    if os.path.exists(iqa_cache_path):
        print(f"Loading IQA cache from {iqa_cache_path}...")
        iqa_cache = np.load(iqa_cache_path, allow_pickle=True).item()
    else:
        print(f"WARNING: IQA cache not found at {iqa_cache_path}. Using default score 0.7.")
        iqa_cache = {}

    # Clés d'attributs utilisées dans l'entraînement et l'évaluation
    BINARY_KEYS = [
        "gender", "hair", "sleeve", "down_length", "lower_type",
        "hat", "backpack", "bag", "handbag"
    ]
    MULTI_KEYS = {"age": 4, "upper_color": 8, "lower_color": 9}
    
    if not skip_phase1:
        # --- PHASE 1 : Entraînement des branches (Apparence + Attributs) ---
        print(f">>> Phase 1 : Entraînement des branches APN et APAN pendant {num_epochs_branches} époques...", flush=True)

        # Évaluation rapide AVANT entraînement (désactivée par défaut pour debug rapide)
        if run_quick_eval:
            print(f"[Phase 1][Avant entraînement] Quick evaluation on train set:", flush=True)
            quick_eval(model, train_loader, device, phase_name="Phase1-Start")

        # Phase 1 : Entraînement des deux backbones + branches (selon papier MSPA)
        print(">>> Phase 1 : Configuration des paramètres entraînables...", flush=True)
        print("    - Entraînement des DEUX backbones ResNet50 (fine-tuning pour ReID)", flush=True)
        print("      * backbone_apn (4 blocks) pour APN", flush=True)
        print("      * backbone_apan (5 blocks) pour APAN", flush=True)
        print("    - Entraînement des branches APN et APAN", flush=True)
        print("    - Gel de la fusion et des FC finaux (pas encore utilisés)", flush=True)
        
        # Les DEUX backbones sont entraînables (fine-tuning indépendant)
        for param in model.backbone_apn.parameters():
            param.requires_grad = True
        for param in model.backbone_apan.parameters():
            param.requires_grad = True
        
        # Les branches APN et APAN sont entraînables
        for param in model.apn.parameters():
            param.requires_grad = True
        for param in model.apan.parameters():
            param.requires_grad = True
        
        # On freeze la fusion et les FC finaux (pas encore utilisés en Phase 1)
        for param in model.fusion.parameters():
            param.requires_grad = False
        for param in model.part_fc.parameters():
            param.requires_grad = False
        for param in model.classifier_global.parameters():
            param.requires_grad = False

        optimizer_phase1 = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, momentum=0.9, weight_decay=5e-4)
        criterion_id = nn.CrossEntropyLoss()
        criterion_bce = nn.BCEWithLogitsLoss()
        criterion_ce = nn.CrossEntropyLoss()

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
                    images, pids, _, img_paths, attrs = batch
                else:
                    images, pids, _, img_paths = batch
                    attrs = None
                images, pids = images.to(device), pids.to(device)
                
                # Retrieve IQA scores from cache
                batch_scores = []
                for p in img_paths:
                    if p in iqa_cache:
                        batch_scores.append(iqa_cache[p])
                    else:
                        # Fallback if path not in cache (e.g. slight path mismatch or missing)
                        batch_scores.append(0.7) 
                iqa_scores = torch.tensor(batch_scores, dtype=torch.float32).to(device)
                optimizer_phase1.zero_grad()
                logits_apn, logits_apan, _, _ = model(images, iqa_score=iqa_scores)
                # Loss APN (ID) -- validate targets against each branch logits
                loss_apn = 0.0
                try:
                    for l in logits_apn:
                        _validate_targets_for_logits(l, pids, name="apn branch")
                    loss_apn = sum([criterion_id(l, pids) for l in logits_apn]) / len(logits_apn)
                except Exception as e:
                    print(f"[Phase 1] Error computing APN loss at batch {batch_idx} (shapes logits_apn: {[l.shape for l in logits_apn]}, pids: {pids.shape}): {e}", flush=True)
                    raise
                loss_attr = torch.tensor(0.0, device=device)
                # Si attributs présents, loss attributs
                if attrs is not None:
                    batch_attrs = attrs  # attrs is dict of lists from DataLoader collation
                    # Binaires (BCE)
                    for k in BINARY_KEYS:
                        if k in logits_apan:
                            pred = logits_apan[k]
                            target = batch_attrs[k].to(device=device, dtype=torch.float32)
                            if pred.shape != target.shape:
                                continue
                            loss_b = criterion_bce(pred, target)
                            if torch.isfinite(loss_b):
                                loss_attr = loss_attr + loss_b
                    # Multi-classes (CrossEntropy)
                    for k, ncls in MULTI_KEYS.items():
                        if k in logits_apan:
                            pred = logits_apan[k]
                            target = batch_attrs[k].to(device=device, dtype=torch.long)
                            if pred.shape[0] != target.shape[0]:
                                continue
                        # we already checked shapes; additionally validate on CPU
                        t_cpu = target.detach().cpu()
                        if (t_cpu < 0).any() or (t_cpu >= ncls).any():
                            continue
                        try:
                            _validate_targets_for_logits(pred, target, name=f"apan {k}")
                            loss_m = criterion_ce(pred, target)
                            if torch.isfinite(loss_m):
                                loss_attr = loss_attr + loss_m
                        except Exception as e:
                            print(f"[Phase 1] Skipping attribute loss for {k} due to: {e}", flush=True)
                # Total loss with Lambda = 1.9 (Paper Protocol)
                loss = loss_apn + 1.9 * loss_attr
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
                if isinstance(logits_apan, dict) and batch_attrs is not None:
                    # Binaires
                    for k in BINARY_KEYS:
                        if k in logits_apan:
                            pred = (logits_apan[k] > 0).long().cpu().numpy()
                            target = np.array(batch_attrs[k])
                            if len(pred.shape) > 1:
                                pred = pred.squeeze()
                            if len(target.shape) > 1:
                                target = target.squeeze()
                            # Robust check: skip if shape mismatch
                            if pred.shape != target.shape:
                                continue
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
                    print(f"[Phase 1][Epoch {epoch+1}/{num_epochs_branches}][Batch {batch_idx+1}/{num_batches}] Loss APN: {loss_apn.item():.4f} | Loss Attr: {loss_attr.item() if isinstance(loss_attr, torch.Tensor) else 0.0:.4f} | Loss Total: {loss.item():.4f} | Acc APN: {acc_apn:.2%} | Acc APAN Bin: {acc_attr_bin:.2%} | Acc APAN Multi: {acc_attr_multi:.2%}", flush=True)
            epoch_time = time.time() - start_time
            print(f"[Phase 1][Epoch {epoch+1}/{num_epochs_branches}] Avg Loss: {running_loss/num_batches:.4f} | Avg APN: {running_loss_apn/num_batches:.4f} | Avg Attr: {running_loss_attr/num_batches:.4f} | Time: {epoch_time:.1f}s", flush=True)
            # Sauvegarde périodique des branches (tous les 5 époques)
            if (epoch + 1) % 5 == 0:
                apn_path = os.path.join(save_dir, f"apn_epoch_{epoch+1}.pth")
                apan_path = os.path.join(save_dir, f"apan_epoch_{epoch+1}.pth")
                print(f"Saving branches to {apn_path} and {apan_path}...", flush=True)
                torch.save(model.apn.state_dict(), apn_path)
                torch.save(model.apan.state_dict(), apan_path)
                # Évaluation rapide sur train_loader
                print(f"[Phase 1][Epoch {epoch+1}] Quick evaluation on train set:", flush=True)
                quick_eval(model, train_loader, device, phase_name=f"Phase1-Epoch{epoch+1}")
    else:
        # --- SKIP PHASE 1 : charger les branches depuis des checkpoints ---
        print(">>> Skip Phase 1 : chargement des branches APN et APAN depuis checkpoints...", flush=True)
        apn_ckpt = "checkpoints/apn_epoch_10.pth"
        apan_ckpt = "checkpoints/apan_epoch_10.pth"
        try:
            map_loc = torch.device(device) if isinstance(device, str) else device
        except Exception:
            map_loc = torch.device("cpu")
        try:
            apn_state = torch.load(apn_ckpt, map_location=map_loc)
            apan_state = torch.load(apan_ckpt, map_location=map_loc)
            model.apn.load_state_dict(apn_state)
            model.apan.load_state_dict(apan_state)
            print(f"Loaded APN from {apn_ckpt} and APAN from {apan_ckpt}", flush=True)
        except Exception as e:
            print(f"[Phase 1][Skip] Failed to load branch checkpoints: {e}", flush=True)
            raise

    # --- TRANSITION : On freeze les branches et les backbones ---
    print(">>> Transition : Gel des backbones et branches, dégel du bloc de fusion...", flush=True)
    
    # On freeze tout le modèle (y compris les DEUX backbones)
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
    optimizer_phase2 = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, momentum=0.9, weight_decay=5e-4)

    # --- PHASE 2 : Entraînement du bloc de fusion ---
    print(f">>> Phase 2 : Entraînement exclusif du bloc de Fusion et FC pendant {num_epochs_fusion} époques...", flush=True)
    
    # Évaluation rapide AVANT entraînement phase 2
    if run_quick_eval:
        print(f"[Phase 2][Avant entraînement] Quick evaluation on train set:", flush=True)
        quick_eval(model, train_loader, device, phase_name="Phase2-Start")

    for epoch in range(num_epochs_fusion):
        model.train()
        running_loss = 0.0
        start_time = time.time()
        for i, batch in enumerate(train_loader):
            # Support both (img, pid, camid, img_path, attrs) and (img, pid, camid, img_path)
            if len(batch) == 5:
                images, pids, _, img_paths, attrs = batch
            else:
                images, pids, _, img_paths = batch
                attrs = None
            images, pids = images.to(device), pids.to(device)
            # Calcul IQA (ton score pour alpha)
            batch_scores = []
            for p in img_paths:
                if p in iqa_cache:
                    batch_scores.append(iqa_cache[p])
                else:
                    batch_scores.append(0.7)
            iqa_scores = torch.tensor(batch_scores, dtype=torch.float32).to(device)
            optimizer_phase2.zero_grad()
            # Phase 2 forward
            _, _, logits_global, _ = model(images, iqa_score=iqa_scores)
            try:
                _validate_targets_for_logits(logits_global, pids, name="logits_global in phase2")
                loss_final = criterion_id(logits_global, pids)
            except Exception as e:
                print(f"[Phase 2] Error computing global loss at batch {i} (logits_global.shape={logits_global.shape}, pids.shape={pids.shape}): {e}", flush=True)
                raise
            loss_final.backward()
            optimizer_phase2.step()
            running_loss += loss_final.item()
            # Accuracy global
            pred_global = logits_global.argmax(dim=1)
            acc_global = (pred_global == pids).float().mean().item()
            # Logs batchs : uniquement tous les 100 batchs
            if (i+1) % 100 == 0:
                print(f"[Phase 2][Epoch {epoch+1}/{num_epochs_fusion}][Batch {i+1}/{num_batches}] Loss Global: {loss_final.item():.4f} | Acc Global: {acc_global:.2%}", flush=True)
        epoch_time = time.time() - start_time
        print(f"[Phase 2][Epoch {epoch+1}/{num_epochs_fusion}] Avg Loss: {running_loss/num_batches:.4f} | Time: {epoch_time:.1f}s", flush=True)
        # Évaluation rapide tous les 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"[Phase 2][Epoch {epoch+1}] Quick evaluation on train set:", flush=True)
            quick_eval(model, train_loader, device, phase_name=f"Phase2-Epoch{epoch+1}")

    # Sauvegarde finale de l'entièreté du modèle
    final_path = os.path.join(save_dir, "global_reid_final.pth")
    print(f"Saving final model to {final_path}...", flush=True)
    torch.save({
        'model_state_dict': model.state_dict(),
    }, final_path)

    return model
