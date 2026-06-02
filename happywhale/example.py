"""Minimal end-to-end example.

    python -m happywhale.example enroll/ query.jpg

Enrolls every image under a folder (one subfolder per individual, folder name =
label) into a catalogue, then identifies a query photo against it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from happywhale import HappywhaleEmbedder, FinCatalogue

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(enroll_dir: str, query: str) -> None:
    emb = HappywhaleEmbedder()
    print(f"model loaded on {emb.device}, embedding dim = {emb.embedding_dim}")

    cat = FinCatalogue()
    for label_dir in sorted(Path(enroll_dir).iterdir()):
        if not label_dir.is_dir():
            continue
        photos = [p for p in label_dir.iterdir() if p.suffix.lower() in IMG_EXT]
        if not photos:
            continue
        # average all photos of an individual into one robust gallery vector
        vecs = emb.embed_batch([str(p) for p in photos])
        mean = vecs.mean(axis=0)
        cat.add(label_dir.name, label_dir.name, mean / (np.linalg.norm(mean) + 1e-9))
        print(f"  enrolled {label_dir.name} from {len(photos)} photo(s)")

    print(f"\ntop matches for {query}:")
    for fin_id, label, sim in cat.match(emb.embed(query), top_n=5):
        print(f"  {label:20s} similarity={sim:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
