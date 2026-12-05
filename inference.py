from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import os
import pickle
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms
from torch.nn import Dropout, Linear, LogSigmoid, SELU, Sequential


MODEL_PATH = Path(__file__).resolve().parent / "models" / "cerebrovision_resnet50_model.pt"
MAX_IMAGE_PIXELS = 20_000_000
IMAGE_SIZE = (224, 224)
CLASS_LABELS = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary",
}


class InvalidImageError(ValueError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    class_id: int
    label: str
    mime_type: str


def _build_model():
    model = models.resnet50(weights=None)
    n_inputs = model.fc.in_features
    model.fc = Sequential(
        Linear(n_inputs, 2048),
        SELU(),
        Dropout(p=0.4),
        Linear(2048, 2048),
        SELU(),
        Dropout(p=0.4),
        Linear(2048, 4),
        LogSigmoid(),
    )
    return model


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.is_file():
        raise ModelUnavailableError("The classifier weights are missing.")

    torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", "2"))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model().to(device)
    try:
        state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ModelUnavailableError("The classifier weights could not be loaded.") from exc

    model.eval()
    return model, device


def _decode_image(image_bytes):
    if not image_bytes:
        raise InvalidImageError("Choose a non-empty PNG or JPEG image.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"PNG", "JPEG"}:
                raise InvalidImageError("Only PNG and JPEG images are supported.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidImageError("The image dimensions are too large.")
            mime_type = Image.MIME[source.format]
            source.verify()

        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
            return image.convert("RGB"), mime_type
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The uploaded file is not a valid PNG or JPEG image.") from exc


def predict_image(image_bytes):
    image, mime_type = _decode_image(image_bytes)
    tensor = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
    ])(image).unsqueeze(0)

    model, device = _load_model()
    with torch.inference_mode():
        scores = model(tensor.to(device))

    if scores.ndim != 2 or scores.shape[0] != 1 or scores.shape[1] != 4:
        raise ModelUnavailableError("The classifier returned an unexpected output shape.")

    # Index 0 is not represented in the training dataset; only tumor classes are trained.
    class_id = int(torch.argmax(scores[0, 1:]).item()) + 1
    return Prediction(class_id=class_id, label=CLASS_LABELS[class_id], mime_type=mime_type)


def check_model_ready():
    _load_model()
