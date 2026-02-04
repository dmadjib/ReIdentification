"""
Visualisation complète : IQA scores vs Performance ReID

Génère :
- Courbes de performance par branche (APN, APAN, Global)
- Distribution des scores IQA
- Corrélation IQA vs mAP par image
- Visualisation d'images avec scores IQA
- Heatmaps de confusion
- Comparaison alpha appris vs fixe
- Top-10 retrieval pour query images
- Activation heatmaps APN/APAN

Usage:
    python experiments/visualize_iqa_performance.py --checkpoint checkpoints/full_model_best.pth
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Model.model import GlobalReIDNetwork
from src.Training_evaluation.train_2 import build_full_dataloaders
from src.Training_evaluation.utils import _load_iqa_cache, _unpack_batch


class PerformanceAnalyzer:
    def __init__(self, model, device, iqa_cache):
        self.model = model
        self.device = device
        self.iqa_cache = iqa_cache
        self.model.eval()
    
    def extract_features_with_branches(self, loader):
        """Extract features from all branches + IQA scores."""
        results = {
            'apn_features': [],
            'apan_features': [],
            'global_features': [],
            'labels': [],
            'cams': [],
            'img_paths': [],
            'iqa_scores': [],
            'alpha_values': [],
        }
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Extracting features"):
                images, labels, cams, img_paths, _ = _unpack_batch(batch)
                images = images.to(self.device)
                
                # Get IQA scores
                iqa_scores = []
                for path in img_paths:
                    score = self.iqa_cache.get(str(path), 0.7)
                    iqa_scores.append(score)
                iqa_tensor = torch.tensor(iqa_scores, device=self.device, dtype=images.dtype).view(-1, 1)
                
                # Forward through model
                feats_apn = self.model.backbone_apn(images)
                feats_apan = self.model.backbone_apan(images)
                
                apn_x = feats_apn.get("layer3")
                apan_x = feats_apan.get("layer4")
                
                # Get features from each branch
                _, apn_feat = self.model.apn(apn_x, is_train=False)
                _, apan_feat = self.model.apan(apan_x)
                
                # Get alpha
                iqa_normalized = self.model._prepare_iqa_score(
                    iqa_tensor, batch_size=apn_feat.size(0),
                    device=self.device, dtype=images.dtype
                )
                alpha = self.model.alpha_head(iqa_normalized)
                
                # Get global features
                v = self.model.apn_proj(apn_feat)
                a = self.model.apan_proj(apan_feat)
                fused = torch.cat([(1.0 - alpha) * v, alpha * a], dim=1)
                global_feat = self.model.part_fc(fused)
                
                # Store
                results['apn_features'].append(F.normalize(apn_feat, p=2, dim=1).cpu())
                results['apan_features'].append(F.normalize(apan_feat, p=2, dim=1).cpu())
                results['global_features'].append(F.normalize(global_feat, p=2, dim=1).cpu())
                results['labels'].append(labels)
                results['cams'].append(torch.as_tensor(cams) if cams is not None else None)
                results['img_paths'].extend(img_paths)
                results['iqa_scores'].extend(iqa_scores)
                results['alpha_values'].append(alpha.cpu())
        
        # Concatenate
        for k in ['apn_features', 'apan_features', 'global_features', 'labels', 'alpha_values']:
            results[k] = torch.cat(results[k], dim=0)
        
        if results['cams'][0] is not None:
            results['cams'] = torch.cat(results['cams'], dim=0)
        else:
            results['cams'] = None
        
        return results
    
    def compute_branch_performance(self, query_data, gallery_data, branch='global'):
        """Compute mAP for a specific branch."""
        qf = query_data[f'{branch}_features']
        gf = gallery_data[f'{branch}_features']
        ql = query_data['labels'].numpy()
        gl = gallery_data['labels'].numpy()
        qc = query_data['cams'].numpy() if query_data['cams'] is not None else None
        gc = gallery_data['cams'].numpy() if gallery_data['cams'] is not None else None
        
        # Compute distance matrix
        distmat = 1.0 - torch.mm(qf, gf.t()).numpy()
        
        # CMC and mAP
        from src.Training_evaluation.evaluate import _compute_cmc_map
        cmc, mAP = _compute_cmc_map(distmat, ql, gl, qc, gc, max_rank=10)
        
        return {
            'rank1': cmc[0],
            'rank5': cmc[4],
            'rank10': cmc[9],
            'mAP': mAP,
            'distmat': distmat,
        }
    
    def get_activation_maps(self, image_path):
        """Generate activation heatmaps for APN and APAN branches."""
        from torchvision import transforms as T
        
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        transform = T.Compose([
            T.Resize((384, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img).unsqueeze(0).to(self.device)
        
        # Hook to capture intermediate features
        activations = {}
        
        def get_activation(name):
            def hook(module, input, output):
                activations[name] = output.detach()
            return hook
        
        # Register hooks
        hook_apn = self.model.backbone_apn.layer3.register_forward_hook(get_activation('apn'))
        hook_apan = self.model.backbone_apan.layer4.register_forward_hook(get_activation('apan'))
        
        # Forward pass through backbones first
        with torch.no_grad():
            feats_apn = self.model.backbone_apn(img_tensor)
            feats_apan = self.model.backbone_apan(img_tensor)
        
        # Remove hooks
        hook_apn.remove()
        hook_apan.remove()
        
        # Generate heatmaps
        heatmaps = {}
        for name in ['apn', 'apan']:
            feat = activations[name].squeeze(0)  # [C, H, W]
            # Average across channels
            heatmap = feat.mean(dim=0).cpu().numpy()
            # Normalize to 0-1
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            heatmaps[name] = heatmap
        
        return heatmaps, img


def plot_iqa_distribution(iqa_scores, output_path):
    """Plot IQA score distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(iqa_scores, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(iqa_scores), color='r', linestyle='--', label=f'Mean: {np.mean(iqa_scores):.2f}')
    axes[0].axvline(np.median(iqa_scores), color='g', linestyle='--', label=f'Median: {np.median(iqa_scores):.2f}')
    axes[0].set_xlabel('IQA Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('IQA Score Distribution')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Box plot
    axes[1].boxplot(iqa_scores, vert=True)
    axes[1].set_ylabel('IQA Score')
    axes[1].set_title('IQA Score Statistics')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_alpha_distribution(alpha_values, output_path):
    """Plot learned alpha distribution."""
    alpha_np = alpha_values.squeeze().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(alpha_np, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[0].axvline(0.5, color='r', linestyle='--', label='α=0.5 (MSPA baseline)')
    axes[0].axvline(np.mean(alpha_np), color='b', linestyle='--', label=f'Mean: {np.mean(alpha_np):.3f}')
    axes[0].set_xlabel('Alpha (α)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Learned Alpha Distribution')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # CDF
    sorted_alpha = np.sort(alpha_np)
    cdf = np.arange(1, len(sorted_alpha) + 1) / len(sorted_alpha)
    axes[1].plot(sorted_alpha, cdf, linewidth=2)
    axes[1].axvline(0.5, color='r', linestyle='--', alpha=0.5, label='α=0.5')
    axes[1].set_xlabel('Alpha (α)')
    axes[1].set_ylabel('CDF')
    axes[1].set_title('Cumulative Distribution of Alpha')
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_iqa_vs_alpha(iqa_scores, alpha_values, output_path):
    """Plot correlation between IQA and learned alpha."""
    alpha_np = alpha_values.squeeze().numpy()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Scatter plot with color by density
    h = ax.hexbin(iqa_scores, alpha_np, gridsize=30, cmap='YlOrRd', mincnt=1)
    
    # Add regression line
    z = np.polyfit(iqa_scores, alpha_np, 1)
    p = np.poly1d(z)
    iqa_sorted = np.sort(iqa_scores)
    ax.plot(iqa_sorted, p(iqa_sorted), "r--", linewidth=2, label=f'Linear fit: α={z[0]:.3f}*IQA + {z[1]:.3f}')
    
    # Correlation
    corr = np.corrcoef(iqa_scores, alpha_np)[0, 1]
    
    ax.set_xlabel('IQA Score', fontsize=12)
    ax.set_ylabel('Learned Alpha (α)', fontsize=12)
    ax.set_title(f'IQA vs Alpha Correlation (r={corr:.3f})', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.colorbar(h, ax=ax, label='Count')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_performance_comparison(results_dict, output_path):
    """Bar chart comparing branch performances."""
    branches = ['APN Only', 'APAN Only', 'Global (Ours)']
    metrics = ['rank1', 'rank5', 'rank10', 'mAP']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        values = [results_dict['apn'][metric] * 100,
                 results_dict['apan'][metric] * 100,
                 results_dict['global'][metric] * 100]
        
        bars = axes[i].bar(branches, values, color=['skyblue', 'lightcoral', 'lightgreen'], 
                          edgecolor='black', alpha=0.8)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        axes[i].set_ylabel('Performance (%)', fontsize=11)
        axes[i].set_title(f'{metric.upper().replace("RANK", "Rank-")}', fontsize=13, fontweight='bold')
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].set_ylim([0, max(values) * 1.15])
    
    plt.suptitle('Performance Comparison: Branches vs Global Model', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_query_with_top10(query_idx, query_data, gallery_data, distmat, output_path):
    """Visualize query image with top-10 ranked gallery images."""
    query_path = query_data['img_paths'][query_idx]
    query_label = query_data['labels'][query_idx].item()
    query_iqa = query_data['iqa_scores'][query_idx]
    query_alpha = query_data['alpha_values'][query_idx].item()
    
    # Get distances and sort
    distances = distmat[query_idx]
    indices = np.argsort(distances)[:10]
    
    # Create figure
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 6, hspace=0.3, wspace=0.3)
    
    # Query image (larger, spans 2 rows)
    ax_query = fig.add_subplot(gs[:, 0])
    query_img = Image.open(query_path).convert('RGB')
    ax_query.imshow(query_img)
    ax_query.set_title(f'QUERY\nID: {query_label}\nIQA: {query_iqa:.2f}\nα: {query_alpha:.3f}',
                      fontsize=11, fontweight='bold', color='blue')
    ax_query.axis('off')
    
    # Top-10 gallery images
    for i, idx in enumerate(indices):
        row = i // 5
        col = (i % 5) + 1
        ax = fig.add_subplot(gs[row, col])
        
        gallery_path = gallery_data['img_paths'][idx]
        gallery_label = gallery_data['labels'][idx].item()
        gallery_iqa = gallery_data['iqa_scores'][idx]
        dist = distances[idx]
        
        try:
            gallery_img = Image.open(gallery_path).convert('RGB')
            ax.imshow(gallery_img)
            
            # Color based on match
            is_match = gallery_label == query_label
            color = 'green' if is_match else 'red'
            match_str = '✓' if is_match else '✗'
            
            ax.set_title(f'Rank-{i+1} {match_str}\nID: {gallery_label}\nDist: {dist:.3f}\nIQA: {gallery_iqa:.2f}',
                        fontsize=8, color=color, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, 'Error', ha='center', va='center')
        
        ax.axis('off')
    
    plt.suptitle(f'Query Retrieval Results (Top-10)', fontsize=14, fontweight='bold')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_activation_heatmaps(analyzer, image_path, output_path):
    """Visualize APN and APAN activation heatmaps for a given image."""
    heatmaps, original_img = analyzer.get_activation_maps(image_path)
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # APN heatmap
    axes[1].imshow(heatmaps['apn'], cmap='jet')
    axes[1].set_title('APN Activation\n(Layer3 - 1024 channels)', fontsize=11, fontweight='bold')
    axes[1].axis('off')
    
    # APN overlay
    original_resized = np.array(original_img.resize((128, 384)))
    apn_resized = cv2.resize(heatmaps['apn'], (128, 384))
    apn_colored = plt.cm.jet(apn_resized)[:, :, :3] * 255
    overlay_apn = (original_resized * 0.5 + apn_colored * 0.5).astype(np.uint8)
    axes[2].imshow(overlay_apn)
    axes[2].set_title('APN Overlay', fontsize=11, fontweight='bold')
    axes[2].axis('off')
    
    # APAN heatmap
    axes[3].imshow(heatmaps['apan'], cmap='jet')
    axes[3].set_title('APAN Activation\n(Layer4 - 2048 channels)', fontsize=11, fontweight='bold')
    axes[3].axis('off')
    
    # APAN overlay
    apan_resized = cv2.resize(heatmaps['apan'], (128, 384))
    apan_colored = plt.cm.jet(apan_resized)[:, :, :3] * 255
    overlay_apan = (original_resized * 0.5 + apan_colored * 0.5).astype(np.uint8)
    axes[4].imshow(overlay_apan)
    axes[4].set_title('APAN Overlay', fontsize=11, fontweight='bold')
    axes[4].axis('off')
    
    plt.suptitle(f'Feature Activation Maps: {os.path.basename(image_path)}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_performance_vs_iqa_bins(query_data, gallery_data, results_global, output_path, n_bins=5):
    """Plot Rank-1 and mAP vs IQA score bins."""
    iqa_scores = np.array(query_data['iqa_scores'])
    
    # Create bins
    bins = np.percentile(iqa_scores, np.linspace(0, 100, n_bins + 1))
    bin_labels = []
    bin_rank1 = []
    bin_map = []
    bin_counts = []
    
    distmat = results_global['distmat']
    ql = query_data['labels'].numpy()
    gl = gallery_data['labels'].numpy()
    qc = query_data['cams'].numpy() if query_data['cams'] is not None else None
    gc = gallery_data['cams'].numpy() if gallery_data['cams'] is not None else None
    
    from src.Training_evaluation.evaluate import _compute_cmc_map
    
    for i in range(n_bins):
        bin_min = bins[i]
        bin_max = bins[i + 1]
        
        # Get queries in this bin
        if i == n_bins - 1:
            mask = (iqa_scores >= bin_min) & (iqa_scores <= bin_max)
        else:
            mask = (iqa_scores >= bin_min) & (iqa_scores < bin_max)
        
        if mask.sum() == 0:
            continue
        
        # Compute metrics for this bin
        distmat_bin = distmat[mask]
        ql_bin = ql[mask]
        qc_bin = qc[mask] if qc is not None else None
        
        cmc, mAP = _compute_cmc_map(distmat_bin, ql_bin, gl, qc_bin, gc, max_rank=10)
        
        bin_labels.append(f'{bin_min:.1f}-{bin_max:.1f}')
        bin_rank1.append(cmc[0] * 100)
        bin_map.append(mAP * 100)
        bin_counts.append(mask.sum())
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    x = np.arange(len(bin_labels))
    
    # Rank-1
    axes[0].bar(x, bin_rank1, color='steelblue', alpha=0.8, edgecolor='black')
    axes[0].set_xlabel('IQA Score Range', fontsize=11)
    axes[0].set_ylabel('Rank-1 Accuracy (%)', fontsize=11)
    axes[0].set_title('Rank-1 vs IQA Score', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bin_labels, rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(bin_rank1):
        axes[0].text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
    
    # mAP
    axes[1].bar(x, bin_map, color='coral', alpha=0.8, edgecolor='black')
    axes[1].set_xlabel('IQA Score Range', fontsize=11)
    axes[1].set_ylabel('mAP (%)', fontsize=11)
    axes[1].set_title('mAP vs IQA Score', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bin_labels, rotation=45)
    axes[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(bin_map):
        axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
    
    # Sample count
    axes[2].bar(x, bin_counts, color='lightgreen', alpha=0.8, edgecolor='black')
    axes[2].set_xlabel('IQA Score Range', fontsize=11)
    axes[2].set_ylabel('Number of Queries', fontsize=11)
    axes[2].set_title('Query Distribution', fontsize=13, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(bin_labels, rotation=45)
    axes[2].grid(axis='y', alpha=0.3)
    for i, v in enumerate(bin_counts):
        axes[2].text(i, v + 5, f'{v}', ha='center', fontsize=9, fontweight='bold')
    
    plt.suptitle('Performance Analysis by IQA Score Bins', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_sample_images_with_iqa(query_data, output_path, n_samples=20):
    """Visualize sample images with their IQA scores and alpha values."""
    indices = np.random.choice(len(query_data['img_paths']), min(n_samples, len(query_data['img_paths'])), replace=False)
    
    n_cols = 5
    n_rows = (len(indices) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for i, idx in enumerate(indices):
        if i >= len(axes):
            break
        
        img_path = query_data['img_paths'][idx]
        iqa_score = query_data['iqa_scores'][idx]
        alpha = query_data['alpha_values'][idx].item()
        
        try:
            img = Image.open(img_path).convert('RGB')
            axes[i].imshow(img)
            axes[i].axis('off')
            
            # Add text
            title = f"IQA: {iqa_score:.2f}\nα: {alpha:.3f}"
            color = 'green' if iqa_score > 11.5 else 'orange' if iqa_score > 10.5 else 'red'
            axes[i].set_title(title, fontsize=9, color=color, fontweight='bold')
        except Exception as e:
            axes[i].text(0.5, 0.5, f'Error loading\n{os.path.basename(img_path)}', 
                        ha='center', va='center', fontsize=8)
            axes[i].axis('off')
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Sample Query Images with IQA Scores and Alpha Values', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_summary_report(results_dict, query_data, output_path):
    """Create a text summary report."""
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("IQA-BASED REID PERFORMANCE ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        # IQA Statistics
        f.write("IQA SCORE STATISTICS\n")
        f.write("-"*80 + "\n")
        iqa_scores = query_data['iqa_scores']
        f.write(f"Mean:   {np.mean(iqa_scores):.3f}\n")
        f.write(f"Median: {np.median(iqa_scores):.3f}\n")
        f.write(f"Std:    {np.std(iqa_scores):.3f}\n")
        f.write(f"Min:    {np.min(iqa_scores):.3f}\n")
        f.write(f"Max:    {np.max(iqa_scores):.3f}\n\n")
        
        # Alpha Statistics
        f.write("LEARNED ALPHA STATISTICS\n")
        f.write("-"*80 + "\n")
        alpha_np = query_data['alpha_values'].squeeze().numpy()
        f.write(f"Mean:   {np.mean(alpha_np):.3f}\n")
        f.write(f"Median: {np.median(alpha_np):.3f}\n")
        f.write(f"Std:    {np.std(alpha_np):.3f}\n")
        f.write(f"Min:    {np.min(alpha_np):.3f}\n")
        f.write(f"Max:    {np.max(alpha_np):.3f}\n\n")
        
        # Correlation
        corr = np.corrcoef(iqa_scores, alpha_np)[0, 1]
        f.write(f"Correlation IQA vs Alpha: {corr:.3f}\n\n")
        
        # Performance
        f.write("PERFORMANCE BY BRANCH\n")
        f.write("="*80 + "\n")
        for branch, metrics in results_dict.items():
            f.write(f"\n{branch.upper()}\n")
            f.write("-"*80 + "\n")
            for metric, value in metrics.items():
                if metric != 'distmat':
                    f.write(f"{metric:10s}: {value*100:6.2f}%\n")
        
        # Improvements
        f.write("\n" + "="*80 + "\n")
        f.write("IMPROVEMENTS (Global vs APN Only)\n")
        f.write("-"*80 + "\n")
        for metric in ['rank1', 'rank5', 'rank10', 'mAP']:
            improvement = (results_dict['global'][metric] - results_dict['apn'][metric]) * 100
            f.write(f"{metric:10s}: {improvement:+6.2f}%\n")
    
    print(f"Saved: {output_path}")


def main(checkpoint_path, data_dir, output_dir, iqa_cache_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("\nLoading datasets...")
    train_loader, gallery_loader, query_loader = build_full_dataloaders(
        dataset_name="Market-1501",
        data_dir=data_dir,
        attr_mat_path="datasets/market_attribute.mat",
        attr_split="train",
    )
    num_classes = len(train_loader.dataset.dataset.unique_pids)
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    model = GlobalReIDNetwork(num_classes=num_classes).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()
    
    # Load IQA cache
    print("\nLoading IQA cache...")
    try:
        iqa_cache = _load_iqa_cache(iqa_cache_path)
        print(f"Loaded {len(iqa_cache)} IQA scores")
    except:
        print("WARNING: IQA cache not found, using default scores")
        iqa_cache = {}
    
    # Analyze
    analyzer = PerformanceAnalyzer(model, device, iqa_cache)
    
    print("\nExtracting features from query set...")
    query_data = analyzer.extract_features_with_branches(query_loader)
    
    print("\nExtracting features from gallery set...")
    gallery_data = analyzer.extract_features_with_branches(gallery_loader)
    
    # Compute performance for each branch
    print("\nComputing performance...")
    results = {
        'apn': analyzer.compute_branch_performance(query_data, gallery_data, 'apn'),
        'apan': analyzer.compute_branch_performance(query_data, gallery_data, 'apan'),
        'global': analyzer.compute_branch_performance(query_data, gallery_data, 'global'),
    }
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    plot_iqa_distribution(
        query_data['iqa_scores'],
        os.path.join(output_dir, "iqa_distribution.png")
    )
    
    plot_alpha_distribution(
        query_data['alpha_values'],
        os.path.join(output_dir, "alpha_distribution.png")
    )
    
    plot_iqa_vs_alpha(
        query_data['iqa_scores'],
        query_data['alpha_values'],
        os.path.join(output_dir, "iqa_vs_alpha.png")
    )
    
    plot_performance_comparison(
        results,
        os.path.join(output_dir, "performance_comparison.png")
    )
    
    plot_sample_images_with_iqa(
        query_data,
        os.path.join(output_dir, "sample_images.png")
    )
    
    create_summary_report(
        results,
        query_data,
        os.path.join(output_dir, "summary_report.txt")
    )
    
    # Performance vs IQA bins
    plot_performance_vs_iqa_bins(
        query_data,
        gallery_data,
        results['global'],
        os.path.join(output_dir, "performance_vs_iqa_bins.png")
    )
    
    # Top-10 retrieval examples (random queries)
    print("\nGenerating retrieval examples...")
    n_examples = 5
    random_indices = np.random.choice(len(query_data['img_paths']), min(n_examples, len(query_data['img_paths'])), replace=False)
    
    for i, qidx in enumerate(random_indices):
        plot_query_with_top10(
            qidx,
            query_data,
            gallery_data,
            results['global']['distmat'],
            os.path.join(output_dir, f"retrieval_example_{i+1}.png")
        )
    
    # Activation heatmaps (random images)
    print("\nGenerating activation heatmaps...")
    n_heatmaps = 3
    random_heatmap_indices = np.random.choice(len(query_data['img_paths']), min(n_heatmaps, len(query_data['img_paths'])), replace=False)
    
    for i, idx in enumerate(random_heatmap_indices):
        img_path = query_data['img_paths'][idx]
        plot_activation_heatmaps(
            analyzer,
            img_path,
            os.path.join(output_dir, f"heatmap_example_{i+1}.png")
        )
    
    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE!")
    print(f"Results saved to: {output_dir}")
    print("="*80)
    print("\nGenerated files:")
    print("  - iqa_distribution.png")
    print("  - alpha_distribution.png")
    print("  - iqa_vs_alpha.png")
    print("  - performance_comparison.png")
    print("  - performance_vs_iqa_bins.png")
    print("  - sample_images.png")
    print(f"  - retrieval_example_[1-{n_examples}].png")
    print(f"  - heatmap_example_[1-{n_heatmaps}].png")
    print("  - summary_report.txt")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize IQA-based ReID Performance")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/full_model_best.pth",
                       help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, default="datasets/Market-1501-v15.09.15",
                       help="Path to Market-1501 dataset")
    parser.add_argument("--iqa_cache", type=str, default="iqa_cache.npy",
                       help="Path to IQA cache file")
    parser.add_argument("--output_dir", type=str, default="experiments/visualizations",
                       help="Output directory for visualizations")
    
    args = parser.parse_args()
    
    main(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        iqa_cache_path=args.iqa_cache,
    )
