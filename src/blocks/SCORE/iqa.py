import os
import torch
import torchreid
import numpy as np
import torchvision.transforms as T
from scipy.spatial.distance import pdist
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter, ImageDraw

from src.data_treatment.dataset import get_transforms

# Select device once for all IQA computation.
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print(f"Device used: {device}")

# Pretrained ReID backbone used to compute embedding stability under perturbations.
model = torchreid.models.build_model(
    name="resnet50",
    num_classes=751,
    pretrained=True
)

model.eval().to(device)


def calculate_q_score(features):
    # Mean pairwise distance between embeddings: higher distance -> lower quality.
    return np.mean(pdist(features, metric="euclidean"))

def get_iqa(img_path: str, training: bool = True) -> float:
    # Compute IQA by measuring embedding stability across perturbations.
    original_image = Image.open(img_path)

    perturbed_images = []

    perturbed_images += lightning_perturbations(original_image)
    perturbed_images += blur_perturbations(original_image)
    perturbed_images += occlusion_perturbations(original_image)
    perturbed_images += background_perturbations(original_image)
    perturbed_images += noise_perturbations(original_image)

    transform = get_transforms(training)

    # Build tensor list from transformed images.
    to_tensor = T.ToTensor()
    tensors_list = [transform(original_image)]
    tensors_list += [transform(perturbed_image) for perturbed_image in perturbed_images]

    # Ensure every item is a torch.Tensor (convert PIL images if necessary).
    tensors_list = [t if isinstance(t, torch.Tensor) else to_tensor(t) for t in tensors_list]

    batch_tensor = torch.stack(tensors_list).to(device)

    with torch.no_grad():
        embeddings = model(batch_tensor)
        flatten_embeddings = torch.flatten(embeddings, start_dim=1)

    embeddings_np = flatten_embeddings.cpu().numpy()

    iqa_score = calculate_q_score(embeddings_np)

    return float(iqa_score)

def lightning_perturbations(img: Image.Image) -> list[Image.Image]:
    # V-channel shifts in HSV to simulate lighting changes.
    h, s, v= img.convert("HSV").split()
    v_array = np.array(v, dtype=np.int16)
   
    shifts = [-90, -45, 45, 90]
    
    variants = []
    
    for shift in shifts:
        new_v = v_array + shift
        
        new_v = np.clip(new_v, 0, 255).astype(np.uint8)
        
        new_v_img = Image.fromarray(new_v, mode="L")
        new_hsv = Image.merge("HSV", (h, s, new_v_img))
        
        variants.append(new_hsv.convert('RGB'))
        
    return variants


def blur_perturbations(img: Image.Image) -> list[Image.Image]:
    # Gaussian blur at multiple radii.
    variants = []

    sigmas = [1, 1.50, 1.85]

    for sigma in sigmas:
        variants.append(img.copy().filter(ImageFilter.GaussianBlur(radius=sigma)))

    return variants


def occlusion_perturbations(img: Image.Image) -> list[Image.Image]:
    # Add occluding rectangles on each side at various sizes.
    width, height = img.size
    
    pad_w = width * 0.05
    pad_h = height * 0.05
    
    percentages = [0.05, 0.10, 0.15, 0.20]
    
    perturbed_images = []

    for side in range(4):
        for p in percentages:
            img_copy = img.copy()
            draw = ImageDraw.Draw(img_copy)
            
            # Provide a safe default so coords is always defined
            coords = [pad_w, pad_h, pad_w, pad_h]
            if side == 0:
                coords = [pad_w, pad_h, width - pad_w, pad_h + (height * p)]
            elif side == 1:
                coords = [pad_w, height - pad_h - (height * p), width - pad_w, height - pad_h]
            elif side == 2:
                coords = [pad_w, pad_h, pad_w + (width * p), height - pad_h]
            else:
                coords = [width - pad_w - (width * p), pad_h, width - pad_w, height - pad_h]
            
            draw.rectangle(coords, fill="black")
            
            perturbed_images.append(img_copy)
            
    return perturbed_images

def background_perturbations(img: Image.Image) -> list[Image.Image]:
    # Replace background with solid colors through an elliptical mask.
    img = img.convert("RGB")
    width, height = img.size
    
    colors = [(255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 0)]
    scales = [1.2, 1]

    perturbed_images = []

    for scale in scales:
        margin_w = (width * (1 - scale)) / 2
        margin_h = (height * (1 - scale)) / 2
        coords = [margin_w, margin_h, width - margin_w, height - margin_h]
        
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        draw.ellipse(coords, fill=255)
        
        for color in colors:
            bg = Image.new("RGB", (width, height), color)
            
            perturbed_images.append(Image.composite(img, bg, mask))
            
    return perturbed_images


def noise_perturbations(img: Image.Image) -> list[Image.Image]:
    # Inject different noise types to test robustness.
    original_array = np.array(img).astype(float)
    perturbed_images = []

    # Gaussian noise
    scale = 25
    noise = np.random.normal(0, scale, original_array.shape)
    gauss_img = np.clip(original_array + noise, 0, 255).astype(np.uint8)
    perturbed_images.append(Image.fromarray(gauss_img))

    # Salt and pepper noise
    sp_array = np.copy(original_array)
    amount = 0.02
    probs = np.random.rand(*sp_array.shape[:2])
    sp_array[probs < (amount / 2)] = 255  # Salt
    sp_array[(probs >= (amount / 2)) & (probs < amount)] = 0  # Pepper
    perturbed_images.append(Image.fromarray(sp_array.astype(np.uint8)))

    # Speckle noise
    scale = 0.1
    noise = np.random.randn(*original_array.shape) * scale
    speckle_img = np.clip(original_array + original_array * noise, 0, 255).astype(np.uint8)
    perturbed_images.append(Image.fromarray(speckle_img))

    return perturbed_images


def compute_iqa_scores(dataset, cache_file="iqa_cache.npy"):
    # Batch IQA computation with disk cache to avoid recomputation.
    if isinstance(dataset, torch.utils.data.Subset):
        base_dataset = dataset.dataset
        indices = dataset.indices
        img_paths = [base_dataset.img_paths[i] for i in indices]
    else:
        img_paths = dataset.img_paths
    
    print(f"  Computing IQA scores for {len(img_paths)} images...", flush=True)
    
    # Load cache if exists.
    if os.path.exists(cache_file):
        print(f"    Loading cache from {cache_file}", flush=True)
        cache = np.load(cache_file, allow_pickle=True).item()
    else:
        print(f"    No cache found, will create {cache_file}", flush=True)
        cache = {}
    
    iqa_scores = []
    computed = 0
    cached = 0
    
    for i, img_path in enumerate(img_paths):
        if (i + 1) % 500 == 0 or (i + 1) == len(img_paths):
            print(f"    Progress: {i + 1}/{len(img_paths)} (cached: {cached}, computed: {computed})", flush=True)
        
        # Check if score exists in cache
        if img_path in cache:
            iqa_score = cache[img_path]
            cached += 1
        else:
            iqa_score = get_iqa(img_path)
            
            cache[img_path] = iqa_score
            computed += 1
        
        iqa_scores.append(iqa_score)
    
    # Save updated cache.
    print(f"    Saving cache to {cache_file} (total entries: {len(cache)})", flush=True)
    # Save the dict as an object array so it satisfies ArrayLike typing and can be loaded with allow_pickle=True
    np.save(cache_file, np.array(cache, dtype=object))
    
    return iqa_scores
