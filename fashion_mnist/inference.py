"""Inference reconstructs both the model and preprocessing from best.pt."""

from pathlib import Path

import torch
from PIL import Image, ImageOps

from .checkpoint import load_checkpoint
from .config import Config
from .data import build_transform
from .model import build_model
from .training import get_device


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        payload = load_checkpoint(checkpoint)
        if "preprocessing" not in payload:
            raise ValueError("inference expects best.pt, not last.pt")
        self.device = get_device(device)
        self.config = Config(**payload["config"])
        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.preprocessing = payload["preprocessing"]
        self.class_names = tuple(payload["class_names"])
        self.transform = build_transform(self.preprocessing)

    @torch.inference_mode()
    def predict_batch(self, normalized_images: torch.Tensor) -> torch.Tensor:
        """Return CPU probabilities for an already normalized N x 1 x 28 x 28 batch."""
        if normalized_images.ndim != 4 or normalized_images.shape[1:] != (1, 28, 28):
            raise ValueError("expected a batch with shape (N, 1, 28, 28)")
        if len(normalized_images) == 0 or not normalized_images.is_floating_point():
            raise ValueError("expected a nonempty floating-point normalized batch")
        if not torch.isfinite(normalized_images).all().item():
            raise ValueError("images must be finite")
        self.model.eval()
        return self.model(normalized_images.to(self.device)).softmax(1).cpu()

    def predict_image(
        self, image: Image.Image | str | Path, *, top_k: int = 3
    ) -> list[dict]:
        """Accept PIL or a file; grayscale and resize, then reuse saved normalization.

        Input should resemble Fashion-MNIST: a centered light garment on a dark
        background. Resizing cannot correct a different input distribution.
        """
        if not 1 <= top_k <= len(self.class_names):
            raise ValueError("top_k must be between 1 and 10")
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                return self.predict_image(opened, top_k=top_k)
        image = ImageOps.exif_transpose(image).convert("L")
        size = tuple(self.preprocessing["image_size"])
        image = image.resize(size, resample=Image.Resampling.BILINEAR)
        probabilities = self.predict_batch(self.transform(image).unsqueeze(0))[0]
        values, indices = probabilities.topk(top_k)
        return [
            {
                "class_id": index,
                "class_name": self.class_names[index],
                "probability": value,
            }
            for value, index in zip(values.tolist(), indices.tolist(), strict=True)
        ]
