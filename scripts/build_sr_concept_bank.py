"""Build the CLIP text-embedding bank for the soundtrack-residual selectors.

Encodes every concept prompt of configs/soundtrack_residual.json with the same
OpenCLIP model as the cached frame embeddings (ViT-B-32, laion2b_s34b_b79k, the
pinned revision in src/utils/visual_features.py) and writes a .npz with the
unit-normalized embeddings and the bank identity that the selector checks.

    python scripts/build_sr_concept_bank.py --out $PYRO_CACHE/sr_concept_bank.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.selection import soundtrack_residual as sr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(sr.DEFAULT_CONFIG_PATH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    import numpy as np
    import open_clip
    import torch
    from huggingface_hub import hf_hub_download

    from src.utils.visual_features import DEFAULT_CONFIG as VISUAL

    cfg = sr.load_config(args.config)
    if (cfg["clip_model"], cfg["clip_pretrained"]) != (VISUAL["clip_model"], VISUAL["clip_pretrained"]):
        raise SystemExit("concept bank model must match the cached frame-embedding model")
    weights = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "open_clip_model.safetensors",
                              revision=VISUAL["clip_revision"])
    model, _, _ = open_clip.create_model_and_transforms(cfg["clip_model"], pretrained=weights, device=args.device)
    tokenizer = open_clip.get_tokenizer(cfg["clip_model"])
    prompts = sr.concept_prompts(cfg)
    with torch.no_grad():
        emb = model.encode_text(tokenizer(prompts).to(args.device)).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, embeddings=emb.cpu().numpy().astype(np.float32), identity=np.array(sr.bank_identity(cfg)),
             prompts=np.array(prompts))
    print(json.dumps({"out": str(out), "identity": sr.bank_identity(cfg), "config_identity": sr.config_identity(cfg),
                      "concepts": len(prompts), "dims": int(emb.shape[1]), "clip_revision": VISUAL["clip_revision"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
