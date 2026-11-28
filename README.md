# Deepfake Detector — EfficientNet-B0 (PyTorch)

A binary image classifier that predicts whether a face image is **REAL** or **FAKE** (AI-generated / manipulated). It is an ImageNet-pretrained **EfficientNet-B0** fine-tuned end-to-end on the *Deepfake and Real Images* dataset.

| | |
|---|---|
| **Task** | Binary image classification (REAL = 0, FAKE = 1) |
| **Architecture** | EfficientNet-B0 + new 1-logit head |
| **Framework** | PyTorch / torchvision |
| **Input** | RGB image, 224 × 224, ImageNet normalisation |
| **Output** | 1 logit → `sigmoid` = P(fake) |
| **Weights file** | `best_model.pt` (`state_dict`, ~16 MB, ~4.0 M trainable parameters) |
| **Test accuracy** | 86.19 % (threshold 0.5) |
| **Test ROC-AUC** | 0.9604 |

---

## 1. Model architecture

```
EfficientNet-B0 backbone (torchvision, ImageNet weights)
        │  global average pooling → 1280 features
        ▼
Dropout(p = 0.3)
        ▼
Linear(1280 → 1)      ← the only new layer (1,281 parameters)
        ▼
sigmoid → P(fake)
```

The original 1000-class ImageNet classifier was replaced with the single-logit head above. `FAKE` is the **positive class**.

> `best_model.pt` stores only the `state_dict`, so you must rebuild the architecture exactly as shown before loading (see *Usage*).

---

## 2. Dataset

[Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) (by manjilkarki). Folders `Train / Validation / Test`, each with `Real` and `Fake` subfolders.

| Split | Fake | Real | Total |
|---|---:|---:|---:|
| Train | 70,001 | 70,001 | 140,002 |
| Validation | 19,641 | 19,787 | 39,428 |
| Test | 5,492 | 5,413 | 10,905 |

Train is perfectly balanced; validation and test are near-balanced. Check the dataset page for its licence and usage terms before redistributing results.

---

## 3. Training recipe

| Setting | Value |
|---|---|
| Base weights | ImageNet (`EfficientNet_B0_Weights.DEFAULT`) |
| Image size | 224 × 224 |
| Batch size | 256 |
| Max epochs | 8 (early stopping, patience 3 on validation loss) |
| Warm-up | 1 epoch, only the new head trains (backbone frozen) |
| Then | Backbone unfrozen, all layers fine-tuned |
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rates | head 1e-3, backbone 1e-4 |
| Scheduler | CosineAnnealingLR (T_max = epochs) |
| Loss | `BCEWithLogitsLoss` |
| Precision | Mixed precision (AMP, float16) on CUDA |
| Seed | 42 |
| Checkpoint | Best validation loss is saved as `best_model.pt` |

**Augmentation (deliberately mild)** — heavy blur or large crops can destroy the subtle artifacts that reveal a deepfake:

- Resize to 224 × 224
- Random horizontal flip
- Random brightness/contrast jitter (about ±20 %, applied on GPU)

Validation/test use only resize + normalisation.

---

## 4. Results (test set, 10,905 images)

| Metric | Threshold 0.50 | Threshold 0.44 (tuned on val) |
|---|---:|---:|
| Accuracy | 0.8619 | 0.8593 |
| Precision | 0.7998 | 0.7952 |
| Recall | 0.9681 | 0.9707 |
| F1 | 0.8759 | 0.8742 |
| ROC-AUC | 0.9604 | 0.9604 |
| Average precision | 0.9608 | 0.9608 |

The 0.44 threshold was picked on the validation set with Youden's J (TPR − FPR). It did **not** improve test accuracy, so **0.50 is the recommended default**.

### How to read these numbers

- **Very good ranking ability** (AUC 0.96): fake images almost always get a higher score than real ones.
- **High recall (96.8 %)**: the model catches almost every fake.
- **Lower precision (80 %)**: roughly 1 in 5 images flagged FAKE is actually real. Approximately 25 % of real test images are flagged as fake (derived from the reported precision/recall).
- The gap between AUC (0.96) and accuracy (0.86) suggests the validation-optimal threshold does not transfer perfectly to the test distribution.

---

## 5. Explainability

The notebook includes **Grad-CAM** on the last EfficientNet feature map (`model.features`): red/yellow regions push the model toward FAKE. It also analyses false positives by image sharpness (Laplacian variance) to check whether blurry real images are mislabelled.

---

## 6. Usage

```python
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1) rebuild architecture
model = models.efficientnet_b0(weights=None)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
model.eval()

# 2) preprocess (must match training)
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
x = tf(Image.open("image.jpg").convert("RGB")).unsqueeze(0)

# 3) predict
with torch.no_grad():
    p_fake = torch.sigmoid(model(x).squeeze()).item()
print("FAKE" if p_fake >= 0.5 else "REAL", p_fake)
```

Or run the bundled script: `python inference.py image.jpg`.

---

## 7. Files

| File | Description |
|---|---|
| `best_model.pt` | Trained weights (`state_dict`) |
| `inference.py` | Standalone prediction script |
| `test_metrics.csv` | Test-set metrics at both thresholds |
| `README.md` | This model card |

---

## 8. Limitations and responsible use

- **Dataset-specific.** Trained on one dataset; accuracy on other deepfake generators, video frames, compressed social-media images, or different faces/demographics is **not measured** and will likely be lower.
- **False alarms.** Expect a notable false-positive rate on real photos (precision ≈ 80 %). Do not use it as the sole evidence to accuse someone of faking media.
- **Not adversarially robust.** Not tested against adversarial attacks or newer generation methods.
- **Fixed resize.** Images are squashed to 224 × 224 without preserving aspect ratio, as in training.
- **Intended use:** research, education, and as one signal among several in a human-reviewed pipeline. **Not** for legal, forensic, or automated enforcement decisions.

---

## 9. Citation / credits

- Dataset: manjilkarki, *Deepfake and Real Images*, Kaggle.
- Backbone: Tan & Le, *EfficientNet: Rethinking Model Scaling for CNNs* (2019); torchvision implementation.
