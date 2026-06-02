"""Export the embedding path to ONNX for deployment outside Python (e.g. .NET,
C++, onnxruntime in any language).

The exported graph takes a preprocessed ``(N, 3, 768, 768)`` float tensor and
returns the final ``(N, 688)`` L2-normalized embedding, with horizontal-flip TTA
baked in — so the calling side just feeds a preprocessed image and gets the
match-ready vector in one call. Preprocessing (resize 768 bicubic, /255,
inception-normalize, CHW) must be replicated by the caller; see ``embedder.py``.

Usage:
    python -m happywhale.export_onnx cetacean_embedder.onnx
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn

from .embedder import HappywhaleEmbedder


class _ExportWrapper(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        feat = (feat + self.net(torch.flip(x, dims=[3]))) / 2.0  # flip-TTA
        return torch.nn.functional.normalize(feat, dim=1)


def export(path: str = "cetacean_embedder.onnx", opset: int = 17) -> str:
    emb = HappywhaleEmbedder(device="cpu")
    wrapper = _ExportWrapper(emb.net).eval()
    dummy = torch.zeros(1, 3, *emb.image_size, dtype=torch.float32)
    torch.onnx.export(
        wrapper, dummy, path,
        input_names=["input"], output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=opset, dynamo=False,
    )
    print(f"wrote {path}  (input: Nx3x{emb.image_size[0]}x{emb.image_size[1]} -> {emb.embedding_dim}-D)")
    return path


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "cetacean_embedder.onnx")
