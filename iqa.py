import torch
import torchreid
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import torchvision.transforms as T
import torchvision.transforms.functional as F

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print(f"Device used: {device}")

model = torchreid.models.build_model(
    name="resnet50",
    num_classes=751,
    pretrained=True
)

model.eval().to(device)

image_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_iqa(img_path: str) -> float:
    original_image = Image.open(img_path)

    perturbed_images = []

    perturbed_images += lightning_perturbations(original_image)
    perturbed_images += blur_perturbations(original_image)
    perturbed_images += occlusion_perturbations(original_image)
    perturbed_images += background_perturbations(original_image)
    perturbed_images += noise_perturbations(original_image)

    tensors_list = [image_to_tensor(original_image, device)]
    tensors_list += [image_to_tensor(perturbed_image, device) for perturbed_image in perturbed_images]

    batch_tensor = torch.stack(tensors_list).to(device)

    with torch.no_grad():
        embeddings = model(batch_tensor)
        flatten_embeddings = torch.flatten(embeddings, start_dim=1)

    embeddings_np = flatten_embeddings.cpu().numpy()

    # Calcul du score

    return iqa_score


def image_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    w, h = img.size
    max_wh = max(w, h)
    
    hp = (max_wh - w) // 2
    vp = (max_wh - h) // 2
    
    padding = (hp, vp, max_wh - w - hp, max_wh - h - vp)
    padded_img = F.pad(img, padding, fill=0)

    tensor = image_transform(padded_img)
    return tensor.unsqueeze(0).to(device)


def lightning_perturbations(img: Image.Image) -> list[Image.Image]:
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
    variants = []

    sigmas = [1, 1.50, 1.85]

    for sigma in sigmas:
        variants.append(img.copy().filter(ImageFilter.GaussianBlur(radius=sigma)))

    return variants


def occlusion_perturbations(img: Image.Image) -> list[Image.Image]:
    width, height = img.size
    
    pad_w = width * 0.05
    pad_h = height * 0.05
    
    percentages = [0.05, 0.10, 0.15, 0.20]
    
    variantes = []

    for side in range(4):
        for p in percentages:
            img_copy = img.copy()
            draw = ImageDraw.Draw(img_copy)
            
            if side == 0:
                coords = [pad_w, pad_h, width - pad_w, pad_h + (height * p)]
            elif side == 1:
                coords = [pad_w, height - pad_h - (height * p), width - pad_w, height - pad_h]
            elif side == 2:
                coords = [pad_w, pad_h, pad_w + (width * p), height - pad_h]
            elif side == 3:
                coords = [width - pad_w - (width * p), pad_h, width - pad_w, height - pad_h]
            
            draw.rectangle(coords, fill="black")
            
            variantes.append(img_copy)
            
    return variantes

test_imgs = occlusion_perturbations(Image.open("/home/nino/cours/reid-soft-attributes/datasets/Market-1501-v15.09.15/bounding_box_train/1500_c6s3_086542_02.jpg"))

for i, test_img in enumerate(test_imgs):
    test_img.save(f"test{i}.jpg")
