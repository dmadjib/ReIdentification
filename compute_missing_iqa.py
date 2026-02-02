
import os
import torch
from src.data_treatment.dataset import load_dataset, get_transforms
from src.blocks.SCORE.iqa import compute_iqa_scores

def main():
    # Configuration (same as main.py)
    dataset_name = "Market-1501"
    data_dir = "datasets/Market-1501-v15.09.15"
    attr_mat_path = "datasets/market_attribute.mat"
    attr_split = "train"
    
    # We only need test transforms for query and gallery
    test_transform = get_transforms(training=False)
    
    print(f"Loading dataset {dataset_name} from {data_dir}...", flush=True)
    
    # load_dataset returns: train, val, gallery, query
    _, _, gallery_dataset, query_dataset = load_dataset(
        dataset_name=dataset_name,
        data_dir=data_dir,
        train_transform=None, # Not needed
        test_transform=test_transform,
        attr_mat_path=attr_mat_path,
        attr_split=attr_split
    )
    
    print("Datasets loaded.", flush=True)
    print(f"Gallery size: {len(gallery_dataset)}", flush=True)
    print(f"Query size: {len(query_dataset)}", flush=True)
    
    cache_file = "iqa_cache.npy"
    
    print(f"\nComputing/Updating IQA scores in {cache_file}...", flush=True)
    
    print("\n--- Processing Gallery (Test) Dataset ---", flush=True)
    compute_iqa_scores(gallery_dataset, cache_file=cache_file)
    
    print("\n--- Processing Query Dataset ---", flush=True)
    compute_iqa_scores(query_dataset, cache_file=cache_file)
    
    print("\nDone! IQA cache updated.", flush=True)

if __name__ == "__main__":
    main()
