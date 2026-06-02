# happywhale — fin/fluke embeddings from the 1st-place Happywhale model

A small, dependency-light utility that turns a cetacean **dorsal-fin or fluke photo
into a 688-D embedding** you can match on, using the 1st-place solution from the
Kaggle [*Happywhale - Whale and Dolphin Identification*](https://www.kaggle.com/competitions/happy-whale-and-dolphin)
competition (EfficientNetV2-M + ArcFace).

It exists because that model is **surprisingly hard to use for embeddings off the
shelf** — there are three traps, and this module handles all of them:

1. **The public model only outputs species.** The Hugging Face checkpoint
   ([`Saving-Willy/cetacean-classifier`](https://huggingface.co/Saving-Willy/cetacean-classifier))
   exposes a 26-way *species* classifier. The individual-ID embedding you actually
   want for re-identification is the backbone feature *before* the ArcFace head —
   never surfaced by the model card.
2. **The bundled preprocessing is wrong.** The HF wrapper feeds raw 0–255 pixels
   with no normalization and a transposed channel layout. That collapses the
   embedding space — different animals come out ~0.97 cosine apart — so the model
   looks useless. The correct transform is the timm-native one for `tf_` models:
   resize 768 (bicubic) → `/255` → inception-normalize (0.5/0.5/0.5) → CHW.
3. **The `.safetensors` export is broken.** It has reset BatchNorm running-stats
   (and a different backbone), again yielding degenerate embeddings. The real
   trained weights are in `last.ckpt` — which is what this loads.

We rebuild only the embedding path (timm backbone + GeM pooling + BatchNorm neck)
directly from the checkpoint, so there's **no dependency on the original training
stack** (`pytorch_lightning`, `albumentations`). Weights download from the Hugging
Face Hub on first use and are cached; they are not redistributed here.

> On a held-out set of our own bottlenose-dolphin fins, this took top-1 recall from
> ~7% (a finFindR-style ResNet50 embedder) to **~85%** (averaged enrollment) — see
> [the main cetamatch README](../README.md) for the finFindR comparison. Your
> mileage will vary by species and image quality.

---

## Install

```bash
pip install -r happywhale/requirements.txt
# optional, for ONNX export:  pip install onnx onnxruntime
```

Requires Python 3.10+. A CUDA GPU is optional but ~6× faster (EfficientNetV2-M at
768px is ~60 ms/image on a GPU, ~400 ms on CPU).

---

## Quick start

```python
from happywhale import HappywhaleEmbedder, FinCatalogue

emb = HappywhaleEmbedder()                 # downloads weights on first run (cached)

# Build a catalogue (use several photos per individual for a robust vector)
cat = FinCatalogue()
cat.add("dolphin-001", "Flipper", emb.embed("flipper_left.jpg"))
cat.add("dolphin-002", "Notch",   emb.embed("notch_right.jpg"))

# Identify an unknown fin
for fin_id, label, similarity in cat.match(emb.embed("unknown.jpg"), top_n=5):
    print(f"{label:15s} {similarity:.3f}")
```

`embed()` returns a unit (L2-normalized) `(688,)` vector, so cosine similarity is
just a dot product. Inputs may be **file paths or HxWx3 RGB `ndarray`s**.

Embed many at once (feeds the GPU efficiently):

```python
vecs = emb.embed_batch(list_of_paths, batch_size=8)   # (N, 688)
```

There's a runnable end-to-end demo:

```bash
python -m happywhale.example  enrollment_dir/  query.jpg
# enrollment_dir/ has one subfolder per individual (folder name = label)
```

---

## ONNX export (deploy outside Python)

```bash
python -m happywhale.export_onnx  cetacean_embedder.onnx
```

The exported graph takes a preprocessed `(N, 3, 768, 768)` float tensor and returns
the final `(N, 688)` L2-normalized embedding, with horizontal-flip test-time
augmentation baked in — one call per image, no Python needed at inference. If you
run it from another language (C#, C++, JS via onnxruntime), **replicate the
preprocessing exactly**: BGR→RGB, resize to 768×768 *bicubic*, `/255`,
subtract 0.5 / divide 0.5 per channel, layout NCHW.

---

## How matching behaves (rough guide)

Embeddings are unit vectors; match on cosine similarity (or equivalently L2
distance, where `L2² = 2(1 − cos)`). On our data, top-1 matches calibrated roughly
to:

| cosine | L2 distance | interpretation |
|-------:|------------:|----------------|
| ≳ 0.72 | ≲ 0.75 | strong — very likely the same individual |
| 0.50–0.72 | 0.75–1.0 | possible — worth a human check |
| ≲ 0.50 | ≳ 1.0 | weak — probably not in the catalogue |

Calibrate your own thresholds on a labelled subset; these are population-dependent.

---

## Model, license, and citation

This utility code is **MIT** (see [`../LICENSE`](../LICENSE)). The model **weights**
are downloaded from `Saving-Willy/cetacean-classifier` (**Apache-2.0**) and are not
redistributed here. `last.ckpt` is loaded with `torch.load(..., weights_only=False)`
(a Lightning checkpoint); it comes from that same public Apache-2.0 repo.

If you use this in published research, please credit the original solution and
checkpoint:

```
knshnb & charmq (Preferred Dolphin). 1st place solution, Kaggle Happywhale —
Whale and Dolphin Identification (2022).
https://github.com/knshnb/kaggle-happywhale-1st-place

Checkpoint: Saving-Willy/cetacean-classifier (Hugging Face).
```

## Acknowledgments

- The **Preferred Dolphin** team (knshnb, charmq) — the winning solution this builds on.
- **[Saving-Willy](https://huggingface.co/Saving-Willy/cetacean-classifier)** — for
  publishing the trained checkpoint.
- **[The Dolphin Project](https://www.thedolphinproject.org)** — bottlenose dolphin
  catalogue used to validate the embeddings.
