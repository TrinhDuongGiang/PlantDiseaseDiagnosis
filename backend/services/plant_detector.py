
from io import BytesIO

import torch
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

processor = None
model = None


# ==========================================
# 2. ZERO-SHOT CLASSIFICATION LABELS
# ==========================================

CANDIDATES = [
    "a photo of a plant leaf",
    "a photo of a whole plant or tree",
    "a photo of plant roots",
    "a photo of a flower",
    "a photo of an animal",
    "a photo of a person",
    "a photo of a vehicle",
    "a photo of a non-living object",
    "a photo of a landscape without plants"
]

PLANT_LABELS = {
    "a photo of a plant leaf",
    "a photo of a whole plant or tree",
    "a photo of plant roots",
    "a photo of a flower"
}


# ==========================================
# 3. LOAD CLIP MODEL
# ==========================================

def load_plant_detector():

    global processor, model

    if model is not None and processor is not None:
        return

    print(f"Loading CLIP plant detector on {DEVICE}...")

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    print("CLIP plant detector loaded successfully.")


# ==========================================
# 4. PLANT / NON-PLANT DETECTION
# ==========================================

def detect_plant_image(image_bytes):

    if model is None or processor is None:
        raise RuntimeError(
            "CLIP plant detector has not been loaded."
        )

    try:

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):

        raise ValueError(
            "Không thể đọc ảnh này. Bạn vui lòng chọn ảnh khác."
        )

    inputs = processor(
        text=CANDIDATES,
        images=image,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = (
            outputs.logits_per_image.softmax(dim=1)[0]
        )

    best_index = int(
        torch.argmax(probabilities).item()
    )

    best_label = CANDIDATES[best_index]

    confidence = float(
        probabilities[best_index].item()
    )

    is_plant = best_label in PLANT_LABELS

    return {
        "is_plant": is_plant,
        "label": best_label,
        "confidence": round(confidence, 4)
    }
