from pathlib import Path
from PIL import Image

IMG_SIZE = (224, 224)


def preprocess_image(path: str):
    """Load image, convert to RGB and resize to 224x224."""
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    return img


def validate_image(path: str) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        img = preprocess_image(str(p))
        return img.size == IMG_SIZE and img.mode == "RGB"
    except Exception:
        return False
