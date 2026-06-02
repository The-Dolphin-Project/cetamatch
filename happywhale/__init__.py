"""Individual-ID cetacean embeddings from the 1st-place Happywhale model.

See ``happywhale/README.md``. Quick start::

    from happywhale import HappywhaleEmbedder, FinCatalogue

    emb = HappywhaleEmbedder()
    cat = FinCatalogue()
    cat.add("flipper-001", "Flipper", emb.embed("flipper_left.jpg"))
    print(cat.match(emb.embed("unknown.jpg")))
"""
from .embedder import HappywhaleEmbedder, MODEL_REPO
from .match import FinCatalogue

__all__ = ["HappywhaleEmbedder", "FinCatalogue", "MODEL_REPO"]
