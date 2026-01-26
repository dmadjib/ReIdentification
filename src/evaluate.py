"""
Evaluation functions for Global ReID Network
"""

import torch
import numpy as np
from sklearn.metrics import average_precision_score

from .model import GlobalReIDNetwork
from .iqa import get_iqa


def evaluate_model(
    test_loader,
    query_loader,
    checkpoint_path,
    device="cuda"
):
    """Evaluate the global ReID model"""
    print("\n" + "=" * 60)
    print("Evaluating Global ReID Network")
    print("=" * 60)
    
    # Load model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    model = GlobalReIDNetwork(
        num_parts=6,
        apn_feature_dim=256,
        apan_feature_dim=256,
        use_projection=True,
        pretrained_backbone=False
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!")
    
    # Extract features for gallery
    print("\nExtracting gallery features...")
    gallery_features = []
    gallery_pids = []
    gallery_camids = []
    
    with torch.no_grad():
        for images, pids, camids, img_paths in test_loader:
            images = images.to(device)
            
            # Compute IQA scores
            iqa_scores = []
            for img_path in img_paths:
                try:
                    iqa = get_iqa(img_path)
                except:
                    iqa = 0.7
                iqa_scores.append(iqa)
            iqa_scores = torch.tensor(iqa_scores, dtype=torch.float32).to(device)
            
            features = model(images, iqa_score=iqa_scores)
            
            gallery_features.append(features.cpu())
            gallery_pids.extend(pids.cpu().numpy())
            gallery_camids.extend(camids.cpu().numpy())
    
    gallery_features = torch.cat(gallery_features, dim=0)
    gallery_pids = np.array(gallery_pids)
    gallery_camids = np.array(gallery_camids)
    
    print(f"  Gallery size: {len(gallery_features)}")
    
    # Extract features for query
    print("\nExtracting query features...")
    query_features = []
    query_pids = []
    query_camids = []
    
    with torch.no_grad():
        for images, pids, camids, img_paths in query_loader:
            images = images.to(device)
            
            # Compute IQA scores
            iqa_scores = []
            for img_path in img_paths:
                try:
                    iqa = get_iqa(img_path)
                except:
                    iqa = 0.7
                iqa_scores.append(iqa)
            iqa_scores = torch.tensor(iqa_scores, dtype=torch.float32).to(device)
            
            features = model(images, iqa_score=iqa_scores)
            
            query_features.append(features.cpu())
            query_pids.extend(pids.cpu().numpy())
            query_camids.extend(camids.cpu().numpy())
    
    query_features = torch.cat(query_features, dim=0)
    query_pids = np.array(query_pids)
    query_camids = np.array(query_camids)
    
    print(f"  Query size: {len(query_features)}")
    
    # Compute distance matrix
    print("\nComputing distance matrix...")
    distmat = torch.cdist(query_features, gallery_features, p=2).numpy()
    
    # Compute CMC and mAP
    print("\nComputing CMC and mAP...")
    num_query = len(query_pids)
    
    cmc = np.zeros(len(gallery_pids))
    ap_list = []
    
    for q_idx in range(num_query):
        q_pid = query_pids[q_idx]
        q_camid = query_camids[q_idx]
        
        # Sort gallery by distance
        order = np.argsort(distmat[q_idx])
        
        # Remove gallery samples from same camera
        remove = (gallery_pids[order] == q_pid) & (gallery_camids[order] == q_camid)
        keep = np.invert(remove)
        
        # Compute CMC
        matches = (gallery_pids[order[keep]] == q_pid)
        if matches.any():
            first_match = np.where(matches)[0][0]
            cmc[first_match:] += 1
        
        # Compute AP
        if matches.any():
            ap = average_precision_score(matches, -distmat[q_idx][order[keep]])
            ap_list.append(ap)
    
    cmc = cmc / num_query
    mAP = np.mean(ap_list)
    
    # Print results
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
