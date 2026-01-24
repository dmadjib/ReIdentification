"""
Utility functions for Person Re-Identification (APN compliant)
"""

import torch
import torch.nn.functional as F
import numpy as np


def compute_distance_matrix(query_features, gallery_features, metric='cosine'):
    """
    Compute distance matrix between query and gallery features
    """
    if metric == 'cosine':
        # Ensure normalized features
        query_features = F.normalize(query_features, p=2, dim=1)
        gallery_features = F.normalize(gallery_features, p=2, dim=1)

        dist_matrix = []
        batch_size = 2000

        for i in range(0, query_features.size(0), batch_size):
            end_i = min(i + batch_size, query_features.size(0))
            similarity = torch.mm(
                query_features[i:end_i], gallery_features.t()
            )
            dist_batch = 1.0 - similarity
            dist_matrix.append(dist_batch.cpu().numpy())

        dist_matrix = np.vstack(dist_matrix)

    elif metric == 'euclidean':
        m, n = query_features.size(0), gallery_features.size(0)

        query_sq = torch.pow(query_features, 2).sum(dim=1, keepdim=True)
        gallery_sq = torch.pow(gallery_features, 2).sum(dim=1, keepdim=True)

        dist_matrix = []
        batch_size = 2000

        for i in range(0, m, batch_size):
            end_i = min(i + batch_size, m)
            q_batch = query_features[i:end_i]
            q_sq_batch = query_sq[i:end_i]

            dist_batch = q_sq_batch + gallery_sq.t() - 2 * torch.mm(
                q_batch, gallery_features.t()
            )
            dist_batch = torch.clamp(dist_batch, min=0.0).sqrt()
            dist_matrix.append(dist_batch.cpu().numpy())

        dist_matrix = np.vstack(dist_matrix)

    else:
        raise ValueError(f"Unknown metric: {metric}")

    return dist_matrix


def evaluate_ranking(dist_matrix, query_labels, gallery_labels,
                     query_cams=None, gallery_cams=None, max_rank=50):
    """
    Compute CMC and mAP (Market1501 protocol)
    """
    num_q, num_g = dist_matrix.shape
    max_rank = min(max_rank, num_g)

    indices = np.argsort(dist_matrix, axis=1)
    matches = (gallery_labels[indices] == query_labels[:, np.newaxis])

    # Market-1501 protocol: remove same camera + same ID (not mark as error!)
    if query_cams is not None and gallery_cams is not None:
        same_cam = (gallery_cams[indices] == query_cams[:, np.newaxis])
        same_id = matches
        invalid = same_cam & same_id
    else:
        invalid = np.zeros_like(matches, dtype=bool)

    cmc = np.zeros(max_rank)
    all_AP = []
    valid_queries = 0  # Count queries with valid matches

    for q_idx in range(num_q):
        # Remove invalid entries (same cam + same ID) from this query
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

    cmc /= valid_queries  # Divide by queries with matches, not total queries
    mAP = np.mean(all_AP) if all_AP else 0.0

    # Debug: print some statistics
    print(f"    Debug: {valid_queries}/{num_q} queries with matches")
    print(f"    Debug: CMC[0]={cmc[0]:.4f}, CMC[4]={cmc[4]:.4f}, CMC[9]={cmc[9]:.4f}")

    return {
        'mAP': mAP,
        'CMC': cmc,
        'Rank-1': cmc[0],
        'Rank-5': cmc[4] if max_rank >= 5 else None,
        'Rank-10': cmc[9] if max_rank >= 10 else None,
        'Rank-20': cmc[19] if max_rank >= 20 else None
    }


def extract_features_batch(model, dataloader, device):
    """
    Extract APN features: concat(part_feats) + L2 norm
    """
    model.eval()

    all_features, all_labels, all_cams = [], [], []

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
            labels = labels.to(device)

            outputs = model(imgs)

            if isinstance(outputs, dict):
                assert "part_feats" in outputs, \
                    "Model output must contain 'part_feats' for APN evaluation"
                part_feats = outputs["part_feats"]      # list of [B, D]
                features = torch.cat(part_feats, dim=1) # [B, P*D]
                features = F.normalize(features, p=2, dim=1)
            else:
                # Inference path returns a tensor descriptor already
                features = outputs

            all_features.append(features.cpu().contiguous())
            all_labels.append(labels.cpu())

            if cams is not None:
                all_cams.append(cams.cpu())

    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_cams = torch.cat(all_cams, dim=0) if all_cams else None

    return all_features, all_labels, all_cams
