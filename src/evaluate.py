"""
Evaluation functions for Global ReID Network
"""

import time
import torch
import numpy as np
from sklearn.metrics import average_precision_score

from .model import GlobalReIDNetwork
from .iqa import get_iqa


def evaluate_model(
    test_loader,
    query_loader,
    checkpoint_path,
    device="cuda",
    verbose: bool = False
):
    """Evaluate the global ReID model"""
    print("\n" + "=" * 60)
    print("Evaluating Global ReID Network (APN-inspired evaluation)")
    print("=" * 60)

    # Load checkpoint and infer num_classes from saved classifier weights
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Try to locate the classifier weight key to infer number of classes
    cls_key = None
    for k in state_dict.keys():
        if k.endswith('classifier_global.weight') or k.endswith('.classifier_global.weight'):
            cls_key = k
            break
    if cls_key is None:
        # Fallback: look for any key containing 'classifier_global' and 'weight'
        for k in state_dict.keys():
            if 'classifier_global' in k and k.endswith('weight'):
                cls_key = k
                break
    if cls_key is None:
        raise RuntimeError('Failed to infer num_classes from checkpoint: classifier_global.weight not found')

    num_classes = state_dict[cls_key].shape[0]

    model = GlobalReIDNetwork(
        num_classes=num_classes,
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        pretrained_backbone=False
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded successfully! Inferred num_classes={num_classes}")

    def extract_features_with_iqa(model, dataloader, device, verbose: bool = False, prefix: str = ""):
        model.eval()
        all_features, all_labels, all_cams = [], [], []
        start_time = time.time()
        try:
            total_batches = len(dataloader)
        except Exception:
            total_batches = None
        batches_done = 0
        samples_done = 0
        print_interval = max(1, total_batches // 10) if total_batches else 50
        with torch.no_grad():
            for batch in dataloader:
                # Support variable batch structures:
                #  - (imgs, labels)
                #  - (imgs, labels, cams)
                #  - (imgs, labels, cams, img_paths)
                #  - (imgs, labels, cams, img_paths, ...attrs)
                if len(batch) == 2:
                    imgs, labels = batch
                    cams = None
                    img_paths = None
                elif len(batch) == 3:
                    imgs, labels, cams = batch
                    img_paths = None
                elif len(batch) >= 4:
                    # Take first four entries and ignore extras (e.g., attrs)
                    imgs = batch[0]
                    labels = batch[1]
                    cams = batch[2]
                    img_paths = batch[3]
                imgs = imgs.to(device)
                labels = labels.to(device)
                batches_done += 1
                samples_done += imgs.size(0)
                # Progress logging
                if verbose or (total_batches and (batches_done % print_interval == 0)):
                    elapsed = time.time() - start_time
                    if total_batches:
                        eta = elapsed * (total_batches - batches_done) / max(1, batches_done)
                        print(f"[{prefix}] Extracting features: batch {batches_done}/{total_batches} ({samples_done} samples) - elapsed {elapsed:.1f}s ETA {eta:.1f}s", flush=True)
                    else:
                        print(f"[{prefix}] Extracting features: batch {batches_done} (processed {samples_done} samples) - elapsed {elapsed:.1f}s", flush=True)
                # IQA scores
                if img_paths is not None:
                    iqa_scores = []
                    for img_path in img_paths:
                        try:
                            iqa = get_iqa(img_path)
                        except:
                            iqa = 0.7
                        iqa_scores.append(iqa)
                    iqa_scores = torch.tensor(iqa_scores, dtype=torch.float32).to(device)
                    logits_apn, logits_apan, logits_global, char_vec = model(imgs, iqa_score=iqa_scores)
                    features = char_vec
                else:
                    # fallback: use 0.7 for all
                    iqa_scores = torch.full((imgs.size(0),), 0.7, dtype=torch.float32, device=device)
                    logits_apn, logits_apan, logits_global, char_vec = model(imgs, iqa_score=iqa_scores)
                    features = char_vec
                all_features.append(features.cpu().contiguous())
                all_labels.append(labels.cpu())
                if cams is not None:
                    all_cams.append(cams.cpu())
            all_features = torch.cat(all_features, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_cams = torch.cat(all_cams, dim=0) if all_cams else None
        return all_features, all_labels, all_cams

    print("\nExtracting gallery features...")
    gallery_features, gallery_labels, gallery_cams = extract_features_with_iqa(model, test_loader, device, verbose=verbose, prefix="Gallery")
    print(f"  Gallery size: {len(gallery_features)}")

    print("\nExtracting query features...")
    query_features, query_labels, query_cams = extract_features_with_iqa(model, query_loader, device, verbose=verbose, prefix="Query")
    print(f"  Query size: {len(query_features)}")

    # Normalisation des features (cosine distance)
    import torch.nn.functional as F
    query_features = F.normalize(query_features, p=2, dim=1)
    gallery_features = F.normalize(gallery_features, p=2, dim=1)

    # Calcul de la matrice de distances (cosine)
    print("\nComputing distance matrix (cosine)...")
    distmat = 1.0 - torch.mm(query_features, gallery_features.t()).cpu().numpy()

    # Évaluation CMC/mAP (Market-1501 protocol)
    print("\nComputing CMC and mAP (Market-1501 protocol)...")
    # On retire les mêmes caméras et IDs (protocole Market-1501)
    from src.APN.models.config import APNConfig
    max_rank = getattr(APNConfig, 'EVAL_MAX_RANK', 50)
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    matches = (gallery_labels[indices] == query_labels[:, np.newaxis])
    same_cam = (gallery_cams[indices] == query_cams[:, np.newaxis]) if (query_cams is not None and gallery_cams is not None) else np.zeros_like(matches, dtype=bool)
    same_id = matches
    invalid = same_cam & same_id
    cmc = np.zeros(max_rank)
    all_AP = []
    valid_queries = 0
    for q_idx in range(num_q):
        valid_mask = ~invalid[q_idx]
        match = matches[q_idx][valid_mask]
        if not np.any(match):
            continue
        valid_queries += 1
        first_hit = np.where(match)[0][0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1
        num_rel = match.sum()
        precision = np.cumsum(match) / (np.arange(len(match)) + 1)
        AP = (precision * match).sum() / num_rel
        all_AP.append(AP)
    cmc /= valid_queries if valid_queries > 0 else 1
    mAP = np.mean(all_AP) if all_AP else 0.0

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"mAP: {mAP:.2%}")
    print(f"CMC Rank-1: {cmc[0]:.2%}")
    print(f"CMC Rank-5: {cmc[4]:.2%}")
    print(f"CMC Rank-10: {cmc[9]:.2%}")
    print(f"CMC Rank-20: {cmc[19]:.2%}")

    return {
        'mAP': mAP,
        'cmc': cmc,
        'query_features': query_features,
        'gallery_features': gallery_features
    }


def select_best_model(save_dir="checkpoints"):
    """
    Select the best model checkpoint based on validation performance
    
    Args:
        save_dir: Directory containing saved checkpoints
    
    Returns:
        Path to the best checkpoint
    """
    # TODO: Implement checkpoint selection logic
    # For now, return the final checkpoint
    import os
    
    if not os.path.exists(save_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {save_dir}")
    
    # Look for final checkpoint
    final_checkpoint = os.path.join(save_dir, "global_reid_final.pth")
    
    if os.path.exists(final_checkpoint):
        return final_checkpoint
    
    # Otherwise, find the latest checkpoint
    checkpoints = [f for f in os.listdir(save_dir) if f.endswith('.pth')]
    
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint files found in {save_dir}")
    
    # Sort by epoch number if available
    checkpoints.sort()
    latest = os.path.join(save_dir, checkpoints[-1])
    
    return latest
