"""Precompute spatial ResNet50 feature maps for every Flickr8k image."""

import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = ROOT / "data" / "raw" / "Images"
OUTPUT_PATH = ROOT / "data" / "processed" / "image_features.pt"

PROGRESS_EVERY = 1000

PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)


def build_encoder(device: torch.device) -> torch.nn.Module:
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # Drop avgpool + fc to keep spatial feature map: (2048, 7, 7)
    encoder = torch.nn.Sequential(*list(resnet.children())[:-2])
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    return encoder.to(device)


def main() -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    encoder = build_encoder(device)

    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    print(f"Found {len(image_paths)} images in {IMAGES_DIR}")

    features = {}
    start = time.time()

    with torch.no_grad():
        for i, path in enumerate(image_paths, start=1):
            image = Image.open(path).convert("RGB")
            tensor = PREPROCESS(image).unsqueeze(0).to(device)
            feat = encoder(tensor).squeeze(0).cpu()  # (2048, 7, 7)
            features[path.name] = feat

            if i % PROGRESS_EVERY == 0:
                elapsed = time.time() - start
                print(f"Processed {i}/{len(image_paths)} images ({elapsed:.1f}s elapsed)")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, OUTPUT_PATH)

    total_time = time.time() - start
    sample_shape = next(iter(features.values())).shape
    print(f"Saved {len(features)} feature tensors to {OUTPUT_PATH}")
    print(f"Sample feature shape: {tuple(sample_shape)}")
    print(f"Total time: {total_time:.1f}s")


if __name__ == "__main__":
    main()
