"""
Evaluation functions for Global ReID Network
"""

import os
import torch
import numpy as np
from sklearn.metrics import average_precision_score

from .model import GlobalReIDNetwork
from .iqa import get_iqa


def evaluate_model(
    checkpoint_path,
    test_loader=None,
    query_loader=None,
    device="cuda",
    verbose: bool = False,
    use_cache: bool = True,
    cache_dir: str = "cache"
):
    """Evaluate the global ReID model"""
    print("\n" + "=" * 60)
    print("Evaluating Global ReID Network")
    print("=" * 60)

    # 1. Load Checkpoint & Model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Infer num_classes
    cls_key = next((k for k in state_dict.keys() if 'classifier_global.weight' in k), None)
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

    # 2. Setup Cache Paths
    ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
    os.makedirs(cache_dir, exist_ok=True)
    gallery_cache = os.path.join(cache_dir, f"{ckpt_name}_gallery.npz")
    query_cache = os.path.join(cache_dir, f"{ckpt_name}_query.npz")

    # Load IQA cache
    iqa_cache_path = "iqa_cache.npy"
    if os.path.exists(iqa_cache_path):
        print(f"Loading IQA cache from {iqa_cache_path}...")
        iqa_cache = np.load(iqa_cache_path, allow_pickle=True).item()
    else:
        print(f"WARNING: IQA cache not found at {iqa_cache_path}. Using default score 0.7.")
        iqa_cache = {}

    # Helper function for extraction
    def get_features(loader, cache_path, name):
        if use_cache and os.path.exists(cache_path):
            if verbose: print(f"Loading {name} features from cache: {cache_path}")
            data = np.load(cache_path)
            return (
                torch.from_numpy(data['features']),
                torch.from_numpy(data['labels']),
                torch.from_numpy(data['cams']) if 'cams' in data.files else None
            )
        
        if loader is None:
            raise ValueError(f"Cache file {cache_path} not found, but {name} loader is None. Cannot extract features.")

        print(f"\nExtracting {name} features...")
        features, labels, cams = _extract_loop(model, loader, device, iqa_cache)
        
        # Immediate save
        if verbose: print(f"Saving {name} features to cache: {cache_path}")
        np.savez_compressed(
            cache_path, 
            features=features.numpy(), 
            labels=labels.numpy(), 
            cams=cams.numpy() if cams is not None else np.array([])
        )
        return features, labels, cams

    # 3. Get Features (Gallery & Query)
    gallery_features, gallery_labels, gallery_cams = get_features(test_loader, gallery_cache, "Gallery")
    print(f"  Gallery size: {len(gallery_features)}")

    query_features, query_labels, query_cams = get_features(query_loader, query_cache, "Query")
    print(f"  Query size: {len(query_features)}")

    # 4. Compute Metrics
    mAP, cmc = _compute_metrics(query_features, gallery_features, query_labels, gallery_labels, query_cams, gallery_cams)

    return {
        'query_features': query_features,
        'gallery_features': gallery_features,
        'mAP': mAP,
        'cmc': cmc
    }


def select_best_model(save_dir='checkpoints'):
    """
    Select the best checkpoint from the directory.
    For now, defaults to the final model or the latest epoch available.
    """
    final_path = os.path.join(save_dir, "global_reid_final.pth")
    if os.path.exists(final_path):
        return final_path
    
    # Check for other checkpoints
    checkpoints = [f for f in os.listdir(save_dir) if f.endswith('.pth')]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {save_dir}")
        
    # Sort by modification time or name (naive)
    checkpoints.sort(key=lambda x: os.path.getmtime(os.path.join(save_dir, x)))
    return os.path.join(save_dir, checkpoints[-1])


def _extract_loop(model, dataloader, device, iqa_cache=None):
    if iqa_cache is None:
        iqa_cache = {}
    model.eval()
    all_features, all_labels, all_cams = [], [], []
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            # Assume strict batch format: (imgs, labels, cams, img_paths, [attrs])
            # Or at least correct order.
            imgs = batch[0]
            labels = batch[1]
            cams = batch[2] if len(batch) > 2 else None
            img_paths = batch[3] if len(batch) > 3 else None

            imgs = imgs.to(device)
            labels = labels.to(device)

            # IQA scores handling
            if img_paths:
                batch_scores = []
                for p in img_paths:
                    if p in iqa_cache:
                        batch_scores.append(iqa_cache[p])
                    else:
                        batch_scores.append(0.7)
                iqa_tensor = torch.tensor(batch_scores, dtype=torch.float32).to(device)
            else:
                iqa_tensor = torch.full((imgs.size(0),), 0.7, device=device)

            # Model forward
            _, _, _, char_vec = model(imgs, iqa_score=iqa_tensor)
            
            all_features.append(char_vec.cpu())
            all_labels.append(labels.cpu())
            if cams is not None:
                all_cams.append(cams.cpu())
            
            if (i + 1) % 50 == 0:
                print(f"  Batch {i+1}/{len(dataloader)}", end='\r', flush=True)
    
    print("") # Newline after loop
    return (
        torch.cat(all_features, dim=0), 
        torch.cat(all_labels, dim=0), 
        torch.cat(all_cams, dim=0) if all_cams else None
    )


def _compute_metrics(q_feats, g_feats, q_labels, g_labels, q_cams, g_cams, max_rank=50):
    import torch.nn.functional as F
    
    # Normalize
    q_feats = F.normalize(q_feats, p=2, dim=1)
    g_feats = F.normalize(g_feats, p=2, dim=1)

    print("\nComputing distance matrix (cosine)...")
    # distmat = 1 - q * g.T
    distmat = 1.0 - torch.mm(q_feats, g_feats.t()).cpu().numpy()

    print("\nComputing CMC and mAP (Market-1501 protocol)...")
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)

    # Convert to numpy for indexing
    g_labels = g_labels.cpu().numpy()
    q_labels = q_labels.cpu().numpy()
    g_cams = g_cams.cpu().numpy() if g_cams is not None else np.zeros(num_g)
    q_cams = q_cams.cpu().numpy() if q_cams is not None else np.zeros(num_q)

    indices = np.argsort(distmat, axis=1)
    matches = (g_labels[indices] == q_labels[:, np.newaxis])
    
    # Filter same id and same cam
    same_cam = (g_cams[indices] == q_cams[:, np.newaxis])
    same_id = matches
    invalid = same_cam & same_id
    
    cmc = np.zeros(max_rank)
    all_AP = []
    valid_queries = 0

    for q_idx in range(num_q):
        valid_mask = ~invalid[q_idx]
        match_row = matches[q_idx][valid_mask]
        
        if not np.any(match_row):
            continue
            
        valid_queries += 1
        
        # CMC
        first_hit = np.where(match_row)[0][0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1
        
        # mAP
        num_rel = match_row.sum()
        precision = np.cumsum(match_row) / (np.arange(len(match_row)) + 1)
        AP = (precision * match_row).sum() / num_rel
        all_AP.append(AP)

    cmc /= valid_queries if valid_queries > 0 else 1
    mAP = np.mean(all_AP) if all_AP else 0.0

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"mAP: {mAP:.2%}")
    print(f"CMC Rank-1: {cmc[0]:.2%}")
    print(f"CMC Rank-5: {cmc[4]:.2%}")
    
    return mAP, cmc
