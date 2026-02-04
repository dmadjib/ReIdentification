"""
Ablation Study: Comparer l'impact du score IQA sur les performances ReID.

Expériences:
1. MSPA baseline (APN+APAN, alpha=0.5 fixe) 
2. Notre approche (APN+APAN, alpha=IQA-based)
3. APN seul (alpha=0, que visual)
4. APAN seul (alpha=1, que attributs)

Usage:
    python experiments/ablation_study.py --experiment all
    python experiments/ablation_study.py --experiment mspa_baseline
    python experiments/ablation_study.py --experiment iqa_fusion
"""

import argparse
import json
import os
import sys
from datetime import datetime

import torch
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Model.model import GlobalReIDNetwork
from src.Training_evaluation.train_2 import build_full_dataloaders, FullTrainConfig
from src.Training_evaluation.evaluate import evaluate_reid
from src.Training_evaluation.utils import _load_iqa_cache


class FixedAlphaWrapper(torch.nn.Module):
    """Wrapper qui force un alpha fixe (ignore IQA)."""
    
    def __init__(self, model: GlobalReIDNetwork, fixed_alpha: float):
        super().__init__()
        self.model = model
        self.fixed_alpha = fixed_alpha
    
    def forward(self, images, iqa_score=None, is_train=False, **kwargs):
        # Forward normal jusqu'à la fusion
        feats_apn = self.model.backbone_apn(images)
        feats_apan = self.model.backbone_apan(images)
        
        apn_x = feats_apn.get("layer3")
        apan_x = feats_apan.get("layer4")
        
        logits_apn, visual_feat = self.model.apn(apn_x, is_train=is_train)
        logits_apan, attr_feat = self.model.apan(apan_x)
        
        # Alpha FIXE au lieu d'appris
        batch_size = visual_feat.size(0)
        alpha = torch.full((batch_size, 1), self.fixed_alpha, 
                          device=visual_feat.device, dtype=visual_feat.dtype)
        
        v = self.model.apn_proj(visual_feat)
        a = self.model.apan_proj(attr_feat)
        fused = torch.cat([(1.0 - alpha) * v, alpha * a], dim=1)
        
        char_vec = self.model.part_fc(fused)
        
        if is_train:
            char_vec_bn = self.model.bn_neck(char_vec)
            logits_global = self.model.classifier_global(char_vec_bn)
            return logits_apn, logits_apan, logits_global, char_vec
        else:
            return None, None, None, char_vec


def load_model(checkpoint_path: str, num_classes: int, device: str = "cuda"):
    """Charge un modèle depuis un checkpoint."""
    model = GlobalReIDNetwork(num_classes=num_classes)
    
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"WARNING: Checkpoint not found: {checkpoint_path}")
    
    return model.to(device)


def evaluate_with_fixed_alpha(
    model: GlobalReIDNetwork,
    query_loader,
    gallery_loader,
    device: str,
    alpha: float,
    experiment_name: str,
):
    """Évalue le modèle avec un alpha fixe."""
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment_name}")
    print(f"Alpha: {alpha}")
    print(f"{'='*60}")
    
    wrapped_model = FixedAlphaWrapper(model, fixed_alpha=alpha)
    wrapped_model.eval()
    
    # Évaluation avec IQA cache vide (on ignore IQA)
    metrics = evaluate_with_model(wrapped_model, query_loader, gallery_loader, device)
    
    return metrics


def evaluate_with_iqa(
    model: GlobalReIDNetwork,
    query_loader,
    gallery_loader,
    device: str,
    iqa_cache: dict,
    experiment_name: str,
):
    """Évalue le modèle avec alpha appris depuis IQA."""
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment_name}")
    print(f"Alpha: Learned from IQA")
    print(f"{'='*60}")
    
    model.eval()
    metrics = evaluate_reid(
        model=model,
        query_loader=query_loader,
        gallery_loader=gallery_loader,
        device=device,
        iqa_cache=iqa_cache,
        default_score=0.7,
    )
    
    return metrics


def evaluate_with_model(model, query_loader, gallery_loader, device):
    """Évalue un modèle (wrapper ou original)."""
    from src.Training_evaluation.utils import _unpack_batch
    import torch.nn.functional as F
    
    model.eval()
    
    # Extract features
    def extract_features(loader):
        feats, labels, cams = [], [], []
        with torch.no_grad():
            for batch in loader:
                images, batch_labels, batch_cams, _, _ = _unpack_batch(batch)
                images = images.to(device)
                batch_labels = batch_labels.to(device)
                
                _, _, _, char_vec = model(images, iqa_score=None, is_train=False)
                feats.append(char_vec.cpu())
                labels.append(batch_labels.cpu())
                if batch_cams is not None:
                    cams.append(torch.as_tensor(batch_cams).cpu())
        
        feats = torch.cat(feats, dim=0)
        labels = torch.cat(labels, dim=0)
        cams = torch.cat(cams, dim=0) if cams else None
        feats = F.normalize(feats, p=2, dim=1)
        return feats, labels, cams
    
    qf, ql, qc = extract_features(query_loader)
    gf, gl, gc = extract_features(gallery_loader)
    
    # Compute distances
    distmat = 1.0 - torch.mm(qf, gf.t()).numpy()
    ql, gl = ql.numpy(), gl.numpy()
    qc = qc.numpy() if qc is not None else None
    gc = gc.numpy() if gc is not None else None
    
    # CMC and mAP
    from src.Training_evaluation.evaluate import _compute_cmc_map
    cmc, mAP = _compute_cmc_map(distmat, ql, gl, qc, gc, max_rank=10)
    
    print(f"Rank-1: {cmc[0]:.2%} | Rank-5: {cmc[4]:.2%} | Rank-10: {cmc[9]:.2%} | mAP: {mAP:.2%}")
    
    return {
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]),
        "rank10": float(cmc[9]),
        "mAP": float(mAP),
    }


def run_ablation_study(
    checkpoint_path: str,
    dataset_name: str = "Market-1501",
    data_dir: str = "datasets/Market-1501-v15.09.15",
    attr_mat_path: str = "datasets/market_attribute.mat",
    iqa_cache_path: str = "iqa_cache.npy",
    output_dir: str = "experiments/results",
    experiments: list = None,
):
    """Execute l'ablation study complète."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load data
    print("\nLoading datasets...")
    train_loader, gallery_loader, query_loader = build_full_dataloaders(
        dataset_name=dataset_name,
        data_dir=data_dir,
        attr_mat_path=attr_mat_path,
        attr_split="train",
    )
    num_classes = len(train_loader.dataset.dataset.unique_pids)
    print(f"Num classes: {num_classes}")
    
    # Load model
    model = load_model(checkpoint_path, num_classes, device)
    
    # Load IQA cache
    try:
        iqa_cache = _load_iqa_cache(iqa_cache_path)
        print(f"IQA cache loaded: {len(iqa_cache)} entries")
    except:
        print("WARNING: IQA cache not found, using default scores")
        iqa_cache = {}
    
    results = {}
    
    if experiments is None:
        experiments = ["mspa_baseline", "iqa_fusion", "apn_only", "apan_only"]
    
    # Experiment 1: MSPA baseline (alpha = 0.5 fixe)
    if "mspa_baseline" in experiments or "all" in experiments:
        results["mspa_baseline_alpha_0.5"] = evaluate_with_fixed_alpha(
            model, query_loader, gallery_loader, device,
            alpha=0.5,
            experiment_name="MSPA Baseline (α=0.5 fixed)"
        )
    
    # Experiment 2: Notre approche avec IQA
    if "iqa_fusion" in experiments or "all" in experiments:
        results["ours_iqa_fusion"] = evaluate_with_iqa(
            model, query_loader, gallery_loader, device,
            iqa_cache=iqa_cache,
            experiment_name="Ours (α=IQA-based)"
        )
    
    # Experiment 3: APN seul (alpha = 0)
    if "apn_only" in experiments or "all" in experiments:
        results["apn_only_alpha_0"] = evaluate_with_fixed_alpha(
            model, query_loader, gallery_loader, device,
            alpha=0.0,
            experiment_name="APN Only (α=0)"
        )
    
    # Experiment 4: APAN seul (alpha = 1)
    if "apan_only" in experiments or "all" in experiments:
        results["apan_only_alpha_1"] = evaluate_with_fixed_alpha(
            model, query_loader, gallery_loader, device,
            alpha=1.0,
            experiment_name="APAN Only (α=1)"
        )
    
    # Experiment 5: Différentes valeurs d'alpha fixes
    if "alpha_sweep" in experiments or "all" in experiments:
        for alpha in [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]:
            results[f"fixed_alpha_{alpha}"] = evaluate_with_fixed_alpha(
                model, query_loader, gallery_loader, device,
                alpha=alpha,
                experiment_name=f"Fixed α={alpha}"
            )
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"ablation_results_{timestamp}.json")
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    # Print summary table
    print("\n" + "="*80)
    print("ABLATION STUDY SUMMARY")
    print("="*80)
    print(f"{'Experiment':<35} {'Rank-1':>10} {'Rank-5':>10} {'mAP':>10}")
    print("-"*80)
    for exp_name, metrics in results.items():
        print(f"{exp_name:<35} {metrics['rank1']:>10.2%} {metrics['rank5']:>10.2%} {metrics['mAP']:>10.2%}")
    print("="*80)
    
    # Compute improvement
    if "mspa_baseline_alpha_0.5" in results and "ours_iqa_fusion" in results:
        baseline = results["mspa_baseline_alpha_0.5"]
        ours = results["ours_iqa_fusion"]
        print("\nIMPROVEMENT vs MSPA Baseline:")
        print(f"  Rank-1: {ours['rank1'] - baseline['rank1']:+.2%}")
        print(f"  mAP:    {ours['mAP'] - baseline['mAP']:+.2%}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Study for IQA-based ReID")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/full_model_epoch_latest.pth",
                       help="Path to model checkpoint")
    parser.add_argument("--experiment", type=str, nargs="+", 
                       default=["all"],
                       choices=["all", "mspa_baseline", "iqa_fusion", "apn_only", "apan_only", "alpha_sweep"],
                       help="Which experiments to run")
    parser.add_argument("--data_dir", type=str, default="datasets/Market-1501-v15.09.15")
    parser.add_argument("--output_dir", type=str, default="experiments/results")
    
    args = parser.parse_args()
    
    run_ablation_study(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        experiments=args.experiment,
    )
