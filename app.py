import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from pathlib import Path
import json
import gradio as gr
import torch
import torchvision.models as tv_models
import torchvision.transforms as T

# Import our factory
from src.models import get_model_architecture

# 1. Setup
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
device = 'cuda' if torch.cuda.is_available() else 'cpu'

LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"

# ImageNet-1k class indices grouped into the 10 Animals-10 classes
IMAGENET_ANIMAL_MAP = {
    "butterfly": [321, 322, 323, 324, 325, 326],
    "cat": [281, 282, 283, 284, 285],
    "chicken": [7, 8],
    "cow": [345, 346, 347],
    "dog": list(range(151, 269)),
    "elephant": [101, 385, 386],
    "horse": [339],
    "sheep": [348, 349],
    "spider": [72, 73, 74, 75, 76, 77],
    "squirrel": [335],
}

ZERO_SHOT_MODELS = {
    "mobilenetv3 (ImageNet zero-shot)": lambda: tv_models.mobilenet_v3_large(
        weights=tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    ),
    "resnet50 (ImageNet zero-shot)": lambda: tv_models.resnet50(
        weights=tv_models.ResNet50_Weights.IMAGENET1K_V2
    ),
}

def is_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 1024:
            return False
        with open(path, "rb") as f:
            return f.read(len(LFS_HEADER)) == LFS_HEADER
    except OSError:
        return False

# Load Class Names
classes_path = CHECKPOINTS_DIR / "classes.json"
try:
    with open(classes_path, 'r', encoding='utf-8') as f:
        CLASS_NAMES = json.load(f)
except FileNotFoundError:
    print("Warning: classes.json not found. Run main.py first.")
    CLASS_NAMES = list(IMAGENET_ANIMAL_MAP.keys())

# 2. Helper to find available trained models (separating valid weights from LFS pointers)
def scan_models():
    if not CHECKPOINTS_DIR.is_dir():
        return [], []
    valid, missing_lfs = [], []
    for f in sorted(os.listdir(CHECKPOINTS_DIR)):
        if not f.endswith(".pth"):
            continue
        name = f[:-4]
        path = CHECKPOINTS_DIR / f
        if is_lfs_pointer(path):
            missing_lfs.append(name)
        else:
            valid.append(name)
    return valid, missing_lfs

model_cache = {}

def predict_animal(image, model_name):
    if image is None:
        return None

    is_zero_shot = model_name in ZERO_SHOT_MODELS

    if not is_zero_shot:
        weight_path = CHECKPOINTS_DIR / f"{model_name}.pth"
        if not weight_path.is_file():
            return {f"Missing weight file: {weight_path.name}": 1.0}
        if is_lfs_pointer(weight_path):
            return {
                f"{model_name}.pth is a Git LFS pointer (not actual weights). "
                "Replace it with a trained checkpoint or run main.py.": 1.0
            }

    # 3. Model Loading Logic
    if model_name not in model_cache:
        if is_zero_shot:
            try:
                model = ZERO_SHOT_MODELS[model_name]()
            except Exception as e:
                return {f"Error loading {model_name}: {e}": 1.0}
        else:
            # Rebuild architecture
            model = get_model_architecture(model_name, len(CLASS_NAMES), pretrained=False)
            if model is None:
                return {f"Error building architecture: {model_name}": 1.0}
            try:
                state_dict = torch.load(weight_path, map_location=device, weights_only=True)
                model.load_state_dict(state_dict)
            except Exception as e:
                return {f"Error loading {model_name}: {e}": 1.0}

        model.to(device)
        model.eval()
        model_cache[model_name] = model

    # 4. Inference (convert RGBA/grayscale uploads cleanly to RGB)
    image = image.convert("RGB")
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img_t = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model_cache[model_name](img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]

    if is_zero_shot:
        raw_scores = {
            cls: float(probs[IMAGENET_ANIMAL_MAP[cls]].sum())
            for cls in CLASS_NAMES if cls in IMAGENET_ANIMAL_MAP
        }
        total = sum(raw_scores.values())
        if total > 0:
            return {cls: score / total for cls, score in raw_scores.items()}
        return raw_scores

    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

# 5. Launch UI
available_models, missing_lfs_models = scan_models()
dropdown_choices = available_models + list(ZERO_SHOT_MODELS.keys())

description = f"Running on {device.upper()}. Supports Custom CNNs, Transformers, EfficientNets, and pretrained ImageNet zero-shot."
if missing_lfs_models:
    description += (
        f"\n\nNote: {len(missing_lfs_models)} repo checkpoints ({', '.join(missing_lfs_models)}) "
        "are Git LFS pointers missing from GitHub. Using pretrained ImageNet zero-shot by default until you add or train `.pth` weights."
    )

ui = gr.Interface(
    fn=predict_animal,
    inputs=[
        gr.Image(type="pil", label="Upload Animal Image"),
        gr.Dropdown(choices=dropdown_choices, label="Select Model", value=dropdown_choices[0])
    ],
    outputs=gr.Label(num_top_classes=3),
    title="Animals-10 Classifier",
    description=description,
    analytics_enabled=False,
)

if __name__ == "__main__":
    # Clear proxies to ensure localhost is accessible
    for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
        if k in os.environ:
            del os.environ[k]

    ui.launch(server_name="127.0.0.1", share=False)
