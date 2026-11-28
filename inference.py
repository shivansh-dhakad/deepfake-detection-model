"""Deepfake detector inference (EfficientNet-B0, single-logit head).
Usage: python inference.py path/to/image.jpg [--weights best_model.pt] [--threshold 0.5]
Output: P(fake) and verdict. Class index: REAL = 0, FAKE = 1 (positive class).
"""
import argparse
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(weights_path: str, device="cpu"):
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, 1))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()


def predict(model, image_path: str, threshold: float = 0.5, device="cpu"):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    x = tf(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        p_fake = torch.sigmoid(model(x).squeeze()).item()
    return p_fake, ("FAKE" if p_fake >= threshold else "REAL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--weights", default="best_model.pt")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p, verdict = predict(build_model(a.weights, dev), a.image, a.threshold, dev)
    print(f"P(fake) = {p:.4f} -> {verdict} (threshold {a.threshold})")
