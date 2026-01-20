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
        # Optimized euclidean distance: ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a*b
        m, n = query_features.size(0), gallery_features.size(0)
        
        query_sq = torch.pow(query_features, 2).sum(dim=1, keepdim=True)  # [m, 1]
        gallery_sq = torch.pow(gallery_features, 2).sum(dim=1, keepdim=True)  # [n, 1]
        
        # Compute in batches to save memory
        dist_matrix = []
        batch_size = 500
        for i in range(0, m, batch_size):
            end_i = min(i + batch_size, m)
            q_batch = query_features[i:end_i]
            q_sq_batch = query_sq[i:end_i]
            
            dist_batch = q_sq_batch + gallery_sq.t() - 2 * torch.mm(q_batch, gallery_features.t())
            dist_batch = torch.clamp(dist_batch, min=0.0).sqrt()
            dist_matrix.append(dist_batch.cpu().numpy())
        
        dist_matrix = np.vstack(dist_matrix)
        
    elif metric == 'cosine':
        # Cosine distance
        query_norm = torch.nn.functional.normalize(query_features, p=2, dim=1)
        gallery_norm = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
        
        # Compute in batches
        dist_matrix = []
        batch_size = 500
        for i in range(0, query_norm.size(0), batch_size):
            end_i = min(i + batch_size, query_norm.size(0))
            similarity = torch.mm(query_norm[i:end_i], gallery_norm.t())
            dist_batch = 1 - similarity
            dist_matrix.append(dist_batch.cpu().numpy())
        
        dist_matrix = np.vstack(dist_matrix)

    else:
        raise ValueError(f"Unknown metric: {metric}")

    return dist_matrix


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
    
    # Remove gallery samples with same identity AND same camera (if camera info is provided)
    if query_cams is not None and gallery_cams is not None:
        same_cam = (gallery_cams[indices] == query_cams[:, np.newaxis])
        same_id = (gallery_labels[indices] == query_labels[:, np.newaxis])
        # Only remove if BOTH same identity AND same camera
        invalid = same_id & same_cam
        matches = matches & ~invalid
    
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
