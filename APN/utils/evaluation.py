"""
Utility functions for Person Re-Identification
"""

import torch
import numpy as np


def compute_distance_matrix(query_features, gallery_features, metric='euclidean'):
    """
    Compute distance matrix between query and gallery features
    
    Args:
        query_features (torch.Tensor): Query features [N_q, D]
        gallery_features (torch.Tensor): Gallery features [N_g, D]
        metric (str): Distance metric ('euclidean' or 'cosine')
    
    Returns:
        np.ndarray: Distance matrix [N_q, N_g]
    """
    if metric == 'euclidean':
        # Euclidean distance
        m, n = query_features.size(0), gallery_features.size(0)
        
        # Expand dimensions for broadcasting
        query_expanded = query_features.unsqueeze(1).expand(m, n, -1)
        gallery_expanded = gallery_features.unsqueeze(0).expand(m, n, -1)
        
        # Compute L2 distance
        dist_matrix = torch.pow(query_expanded - gallery_expanded, 2).sum(2).sqrt()
        
    elif metric == 'cosine':
        # Cosine distance (1 - cosine similarity)
        query_norm = torch.nn.functional.normalize(query_features, p=2, dim=1)
        gallery_norm = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
        
        # Cosine similarity
        similarity = torch.mm(query_norm, gallery_norm.t())
        
        # Convert to distance
        dist_matrix = 1 - similarity
    
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return dist_matrix.cpu().numpy()


def evaluate_ranking(dist_matrix, query_labels, gallery_labels, 
                     query_cams=None, gallery_cams=None, 
                     max_rank=50):
    """
    Evaluate ranking performance (CMC and mAP)
    
    Args:
        dist_matrix (np.ndarray): Distance matrix [N_q, N_g]
        query_labels (np.ndarray): Query identity labels
        gallery_labels (np.ndarray): Gallery identity labels
        query_cams (np.ndarray): Query camera IDs (optional)
        gallery_cams (np.ndarray): Gallery camera IDs (optional)
        max_rank (int): Maximum rank for CMC
    
    Returns:
        dict: Evaluation metrics (CMC, mAP)
    """
    num_q, num_g = dist_matrix.shape
    
    if num_g < max_rank:
        max_rank = num_g
    
    # Sort by distance
    indices = np.argsort(dist_matrix, axis=1)
    
    matches = (gallery_labels[indices] == query_labels[:, np.newaxis])
    
    # Remove gallery samples with same identity and camera (if camera info is provided)
    if query_cams is not None and gallery_cams is not None:
        same_cam = (gallery_cams[indices] == query_cams[:, np.newaxis])
        matches = matches & ~same_cam
    
    # Compute CMC
    cmc = np.zeros(max_rank)
    all_AP = []
    
    for q_idx in range(num_q):
        # Get query matches
        match = matches[q_idx]
        
        if not np.any(match):
            continue
        
        # CMC
        first_match_idx = np.where(match)[0][0]
        if first_match_idx < max_rank:
            cmc[first_match_idx:] += 1
        
        # Average Precision
        num_rel = np.sum(match)
        tmp_cmc = np.cumsum(match)
        tmp_cmc = tmp_cmc / (np.arange(len(tmp_cmc)) + 1.0)
        tmp_cmc = tmp_cmc * match
        AP = np.sum(tmp_cmc) / num_rel
        all_AP.append(AP)
    
    cmc = cmc / num_q
    mAP = np.mean(all_AP)
    
    return {
        'mAP': mAP,
        'CMC': cmc,
        'Rank-1': cmc[0],
        'Rank-5': cmc[4] if max_rank >= 5 else None,
        'Rank-10': cmc[9] if max_rank >= 10 else None,
        'Rank-20': cmc[19] if max_rank >= 20 else None
    }


def visualize_ranking(query_img, gallery_imgs, dist_matrix, top_k=10):
    """
    Visualize ranking results
    
    Args:
        query_img: Query image
        gallery_imgs: List of gallery images
        dist_matrix: Distance matrix for this query
        top_k: Number of top results to show
    
    Returns:
        Visualization of ranking results
    """
    indices = np.argsort(dist_matrix)[:top_k]
    
    # This is a placeholder - actual visualization would use matplotlib
    results = {
        'query': query_img,
        'top_k_indices': indices,
        'top_k_distances': dist_matrix[indices]
    }
    
    return results


def extract_features_batch(model, dataloader, device='cuda'):
    """
    Extract features for a dataset using batch processing
    
    Args:
        model: APN model
        dataloader: DataLoader for the dataset
        device: Device to use
    
    Returns:
        tuple: (features, labels, camera_ids)
    """
    model.eval()
    
    all_features = []
    all_labels = []
    all_cams = []
    
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 2:
                imgs, labels = batch
                cams = None
            elif len(batch) == 3:
                imgs, labels, cams = batch
            else:
                imgs, labels, cams, _ = batch
            
            imgs = imgs.to(device)
            
            # Extract features
            features = model.extract_features(imgs, normalize=True)
            
            all_features.append(features.cpu())
            all_labels.append(labels)
            
            if cams is not None:
                all_cams.append(cams)
    
    # Concatenate all batches
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    if all_cams:
        all_cams = torch.cat(all_cams, dim=0)
    else:
        all_cams = None
    
    return all_features, all_labels, all_cams
