
import os
import sys
import time
import torch
import torch.optim as optim
import gdown
import importlib
from torch.utils.data import DataLoader

# Add APN directory to path to allow importing modules from it
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'APN'))

try:
    from models import build_apn_model
    from models.losses import APNLoss
    from models.config import APNConfig
    from utils import get_train_transform, get_test_transform, extract_features_batch, evaluate_ranking
    from utils.datasets import Market1501Dataset, collate_fn_reid
    from utils.evaluation import compute_distance_matrix
except ImportError as e:
    print(f"Error importing APN modules: {e}")
    sys.exit(1)

def main():
    # --- Configuration ---
    config = APNConfig()
    config.BATCH_SIZE = 16  # Reduced from 64 to 16 for low GPU memory
    config.NUM_EPOCHS = 60
    config.LEARNING_RATE = 0.0002
    config.WEIGHT_DECAY = 5e-4
    config.STEP_SIZE = 40
    config.GAMMA = 0.1
    config.USE_TRIPLET_LOSS = True
    config.TRIPLET_MARGIN = 0.3
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Dataset Download ---
    os.makedirs("datasets", exist_ok=True)
    
    # Market-1501
    market_path = "datasets/market1501.zip"
    if not os.path.exists(market_path) and not os.path.exists("datasets/Market-1501-v15.09.15"):
        print("Downloading Market-1501...")
        market_fileid = "0B8-rUzbwVRk0c054eEozWG9COHM"
        gdown.cached_download(url=f"https://drive.google.com/uc?id={market_fileid}", path=market_path, postprocess=gdown.extractall)
    else:
        print("Market-1501 dataset dataset already exists or zip found.")

    # DukeMTMC-reID
    duke_path = "datasets/dukemtmc-reid.zip"
    if not os.path.exists(duke_path) and not os.path.exists("datasets/DukeMTMC-reID"):
        print("Downloading DukeMTMC-reID...")
        duke_fileid = "1jjE85dRCMOgRtvJ5RQV9-Afs-2_5dY3O"
        gdown.cached_download(url=f"https://drive.google.com/uc?id={duke_fileid}", path=duke_path, postprocess=gdown.extractall)

    # PETA
    peta_images_path = "datasets/peta.zip"
    peta_labels_path = "datasets/peta_labels.mat"
    if not os.path.exists(peta_images_path) and not os.path.exists("datasets/PETA"): # Assuming unzip folder is PETA or similar
        print("Downloading PETA images...")
        peta_images_fileid = "1tee-eNyo9jXY7OY1Aa6bFmHCLVb3ajS9"
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_images_fileid}", path=peta_images_path, postprocess=gdown.extractall)
    
    if not os.path.exists(peta_labels_path):
        print("Downloading PETA labels...")
        peta_labels_fileid = "1zzdhzDa41DKcoAhyD7ZydrxjBwAPbIWG"
        gdown.cached_download(url=f"https://drive.google.com/uc?id={peta_labels_fileid}", path=peta_labels_path)

    # --- Data Loaders ---
    print("Preparing data loaders...")
    # Update dataset root if extracted folder name is different. Assuming Market-1501-v15.09.15 based on notebook.
    # Note: gdown extractall might create headers. Notebook used 'datasets/Market-1501-v15.09.15'
    dataset_root = 'datasets/Market-1501-v15.09.15'
    
    # Verify dataset root exists just in case
    if not os.path.exists(dataset_root):
        # Fallback check for zip extraction folder
        potential_dirs = [d for d in os.listdir('datasets') if 'Market' in d and os.path.isdir(os.path.join('datasets', d))]
        if potential_dirs:
            dataset_root = os.path.join('datasets', potential_dirs[0])
            print(f"Adjusted dataset root to: {dataset_root}")
        else:
            print(f"Warning: Dataset root {dataset_root} not found. Please check extraction.")

    train_transform = get_train_transform(height=256, width=128)
    test_transform = get_test_transform(height=256, width=128)

    train_dataset = Market1501Dataset(dataset_root, subset='train', transform=train_transform)
    query_dataset = Market1501Dataset(dataset_root, subset='query', transform=test_transform)
    gallery_dataset = Market1501Dataset(dataset_root, subset='gallery', transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_fn_reid, pin_memory=True)
    query_loader = DataLoader(query_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn_reid, pin_memory=True)
    gallery_loader = DataLoader(gallery_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn_reid, pin_memory=True)

    print(f"Market-1501 train: {len(train_dataset)} images, {len(train_dataset.unique_pids)} identities")
    print(f"Market-1501 query: {len(query_dataset)} images, {len(query_dataset.unique_pids)} identities")
    print(f"Market-1501 gallery: {len(gallery_dataset)} images, {len(gallery_dataset.unique_pids)} identities")

    # --- Model Build ---
    print("Building model...")
    num_classes = len(train_dataset.unique_pids)
    model = build_apn_model(
        num_classes=num_classes,
        num_parts=config.NUM_PARTS,
        feature_dim=config.FEATURE_DIM,
        pretrained=config.PRETRAINED,
        use_checkpoint=True
    )
    model = model.to(device)

    # --- Optimization ---
    criterion = APNLoss(
        num_parts=config.NUM_PARTS,
        use_triplet=config.USE_TRIPLET_LOSS,
        triplet_margin=config.TRIPLET_MARGIN,
        triplet_weight=1.0
    )

    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = config.LEARNING_RATE
        weight_decay = config.WEIGHT_DECAY
        if "bias" in key:
            weight_decay = 0.0
        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    optimizer = optim.Adam(params)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40], gamma=config.GAMMA)

    # --- Training Loop ---
    print("Starting training...")
    best_acc = 0.0
    accumulation_steps = 4
    scaler = torch.cuda.amp.GradScaler()

    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(config.NUM_EPOCHS):
        epoch_start = time.time()
        model.train()
        
        total_loss = 0.0
        correct_global = 0
        correct_parts = [0] * config.NUM_PARTS
        total_samples = 0
        
        optimizer.zero_grad()
        
        for batch_idx, (images, labels, camids, img_paths) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss_dict = criterion(outputs, labels)
                loss = loss_dict['total'] / accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            batch_size = images.size(0)
            total_samples += batch_size
            
            with torch.no_grad():
                if 'part_logits' in outputs:
                    for i, part_logits in enumerate(outputs['part_logits']):
                        _, predicted = part_logits.max(1)
                        correct_parts[i] += predicted.eq(labels).sum().item()
                    
                    _, predicted = outputs['part_logits'][0].max(1)
                    correct_global += predicted.eq(labels).sum().item()
            
            total_loss += loss.item() * accumulation_steps
            
            if (batch_idx + 1) % 50 == 0:
                print(f"[{epoch+1}/{config.NUM_EPOCHS}] [{batch_idx + 1}/{len(train_loader)}] "
                      f"Loss: {loss.item() * accumulation_steps:.4f} Acc: {100.*correct_global/total_samples:.2f}%")
        
        scheduler.step()
        
        global_acc = 100. * correct_global / total_samples
        avg_part_acc = sum([100. * c / total_samples for c in correct_parts]) / config.NUM_PARTS
        
        print(f"Epoch {epoch + 1}: Loss={total_loss/len(train_loader):.4f} "
              f"Acc={global_acc:.2f}% PartAcc={avg_part_acc:.2f}% "
              f"Time={time.time()-epoch_start:.1f}s LR={scheduler.get_last_lr()[0]:.6f}")
        
        if global_acc > best_acc:
            best_acc = global_acc
            print(f"New best accuracy: {best_acc:.2f}%")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': global_acc,
                'config': config
            }, 'checkpoints/apn_market1501_best.pth')
        
        # Evaluation every 5 epochs
        if (epoch + 1) % 5 == 0:
            print("Running evaluation...")
            model.eval()
            with torch.no_grad():
                query_features, query_labels, query_cams = extract_features_batch(model, query_loader, device)
                gallery_features, gallery_labels, gallery_cams = extract_features_batch(model, gallery_loader, device)
                dist_matrix = compute_distance_matrix(query_features, gallery_features, metric='euclidean')
                try:
                    metrics = evaluate_ranking(dist_matrix, query_labels.numpy(), gallery_labels.numpy(), query_cams.numpy(), gallery_cams.numpy())
                    print(f"==> Eval: Rank-1={metrics['Rank-1']*100:.2f}% mAP={metrics['mAP']*100:.2f}%\n")
                except Exception as e:
                    print(f"Evaluation failed: {e}")
            model.train()

    print(f"Training completed - Best accuracy: {best_acc:.2f}%")
    
    # Save final model
    torch.save({
        'epoch': config.NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, 'checkpoints/apn_market1501_final.pth')

if __name__ == '__main__':
    main()
