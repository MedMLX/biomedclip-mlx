"""Convert Microsoft BiomedCLIP PyTorch weights into SafeTensors for biomedclip-mlx."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import save_file

UPSTREAM_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def convert(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = Path(hf_hub_download(UPSTREAM_REPO, "open_clip_pytorch_model.bin"))
    vocab_path = Path(hf_hub_download(UPSTREAM_REPO, "vocab.txt"))
    cfg_path = Path(hf_hub_download(UPSTREAM_REPO, "open_clip_config.json"))
    lic_path = Path(hf_hub_download(UPSTREAM_REPO, "LICENSE.md"))

    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    tensors: dict[str, np.ndarray] = {}
    for key, val in sd.items():
        if key == "text.transformer.embeddings.position_ids":
            continue
        arr = val.detach().cpu().to(torch.float32).numpy()
        if key == "visual.trunk.patch_embed.proj.weight" and arr.ndim == 4:
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        tensors[key] = np.ascontiguousarray(arr)

    save_file(tensors, str(output_dir / "model.safetensors"))
    shutil.copy2(vocab_path, output_dir / "vocab.txt")
    shutil.copy2(lic_path, output_dir / "LICENSE")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["architectures"] = ["BiomedCLIP"]
    raw_cfg["model_type"] = "biomedclip"
    (output_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Converted {len(tensors)} tensors to {output_dir / 'model.safetensors'}")


if __name__ == "__main__":
    convert(Path(sys.argv[1]))
