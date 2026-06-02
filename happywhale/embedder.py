"""Individual-ID fin/fluke embeddings from the 1st-place Happywhale model.

Loads the public, Apache-2.0 checkpoint ``Saving-Willy/cetacean-classifier``
(EfficientNetV2-M + ArcFace — the Kaggle *Happywhale - Whale and Dolphin
Identification* winning solution) and exposes the **688-D individual-ID
embedding**: the vector you actually match on.

Two things this module does that the stock Hugging Face model does not, and which
are easy to get silently wrong:

1. **It returns the embedding.** The published model only exposes *species*
   classification (top-3). The individual-ID feature is the backbone output
   *before* the ArcFace head (``SphereClassifier.get_feat``); the model card
   never surfaces it.
2. **It preprocesses correctly.** The published HF wrapper feeds raw 0-255 pixels
   with no normalization and a transposed channel layout. That collapses the
   embeddings — different animals come out ~0.97 cosine apart — so the model
   looks useless for ID. The correct transform is the timm-native one for ``tf_``
   models: resize to 768 (bicubic), ``/255``, inception-normalize (0.5/0.5/0.5),
   CHW.

A third trap: the repo's ``model.safetensors`` is a broken export (reset
BatchNorm stats → degenerate embeddings). The real trained weights are in
``last.ckpt``, which is what we load.

We rebuild only the embedding path (timm backbone + GeM pooling + BatchNorm neck)
from the checkpoint config, so there's no dependency on the original training
code (pytorch_lightning / albumentations). Weights are downloaded from the Hugging
Face Hub on first use (and cached); they are not redistributed here.
"""
from __future__ import annotations

import json
import os
from typing import Sequence, Union

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

MODEL_REPO = "Saving-Willy/cetacean-classifier"

# tf_-prefixed timm models use inception normalization (mean=std=0.5). The published
# HF wrapper omits normalization entirely, which is the bug that collapses embeddings.
_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

ImageInput = Union[str, "os.PathLike[str]", np.ndarray]


class GeM(nn.Module):
    """Generalized-mean pooling — matches the checkpoint's pooling layer."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=self.eps).pow(self.p).mean((-2, -1)).pow(1.0 / self.p)


class _EmbeddingNet(nn.Module):
    """Minimal reconstruction of the checkpoint's embedding path (no Lightning)."""

    def __init__(self, model_name: str, out_indices, gem_p: float):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, in_chans=3, pretrained=False, num_classes=0,
            features_only=True, out_indices=tuple(out_indices),
        )
        dims = self.backbone.feature_info.channels()
        self.global_pools = nn.ModuleList([GeM(gem_p) for _ in out_indices])
        self.neck = nn.BatchNorm1d(int(sum(dims)))
        self.embedding_dim = int(sum(dims))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        h = torch.cat([pool(f) for f, pool in zip(feats, self.global_pools)], dim=1)
        return self.neck(h)  # NOT L2-normalized here; embed() normalizes


class HappywhaleEmbedder:
    """Turn dorsal-fin / fluke photos into matchable 688-D unit embeddings.

    >>> emb = HappywhaleEmbedder()
    >>> v1 = emb.embed("fin_a.jpg")
    >>> v2 = emb.embed("fin_b.jpg")
    >>> float(v1 @ v2)          # cosine similarity (vectors are unit-norm)
    """

    def __init__(self, device: str | None = None, repo: str = MODEL_REPO):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        cfg = json.loads(open(hf_hub_download(repo, "config.json"), encoding="utf-8").read())
        self.image_size = tuple(cfg["image_size"])  # (768, 768)

        net = _EmbeddingNet(cfg["model_name"], cfg["out_indices"], cfg["global_pool"]["p"])

        # IMPORTANT: load from last.ckpt, NOT model.safetensors. The repo's safetensors
        # export has reset BatchNorm running-stats in the neck (running_var=1) and a
        # different backbone — it yields degenerate, non-discriminative embeddings
        # (different animals come out ~0.97 cosine apart). last.ckpt is the real trained
        # model (epoch 30); its state_dict keys map straight onto the modules here.
        ckpt = torch.load(hf_hub_download(repo, "last.ckpt"), map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()}
        missing, _ = net.load_state_dict(state, strict=False)  # unexpected = ArcFace heads + Lightning buffers
        if missing:  # fail loudly rather than return silently-degenerate embeddings
            raise RuntimeError(f"checkpoint is missing embedding weights: {missing[:8]}")

        net.eval().to(self.device)
        self.net = net
        self.embedding_dim = net.embedding_dim

    def _to_tensor(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, (str, os.PathLike)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise ValueError(f"could not read image: {image}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = np.asarray(image)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("array input must be HxWx3 RGB")
        rgb = cv2.resize(rgb, self.image_size, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        rgb = (rgb - _MEAN) / _STD
        return torch.from_numpy(rgb).permute(2, 0, 1).float()

    @torch.no_grad()
    def embed_batch(self, images: Sequence[ImageInput], tta_flip: bool = True,
                    batch_size: int = 8) -> np.ndarray:
        """Embed many images. Returns an ``(N, 688)`` array of L2-normalized rows.

        Each item may be an image path or an HxWx3 RGB ``ndarray``. ``tta_flip``
        averages the embedding of the image and its horizontal mirror (the model's
        own test-time augmentation; modestly improves matching). On a GPU, raise
        ``batch_size`` for throughput; on CPU leave it at 1.
        """
        out = np.zeros((len(images), self.embedding_dim), dtype=np.float32)
        for start in range(0, len(images), max(1, batch_size)):
            chunk = images[start:start + max(1, batch_size)]
            x = torch.stack([self._to_tensor(im) for im in chunk]).to(self.device)
            feat = self.net(x)
            if tta_flip:
                feat = (feat + self.net(torch.flip(x, dims=[3]))) / 2.0
            feat = torch.nn.functional.normalize(feat, dim=1)
            out[start:start + len(chunk)] = feat.float().cpu().numpy()
        return out

    def embed(self, image: ImageInput, tta_flip: bool = True) -> np.ndarray:
        """Embed a single image → ``(688,)`` L2-normalized vector."""
        return self.embed_batch([image], tta_flip=tta_flip)[0]
