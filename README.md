<div align="center">

# BiomedCLIP

Match 2D medical images to text descriptions and embed both in one space with Microsoft BiomedCLIP.

[![PyPI](https://img.shields.io/pypi/v/biomedclip-mlx)](https://pypi.org/project/biomedclip-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/biomedclip-mlx)](https://pypi.org/project/biomedclip-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/biomedclip-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/biomedclip-mlx/blob/v0.1.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/biomedclip-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/biomedclip-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/biomedclip-mlx/main/docs/example.png" alt="Six medical images, a chest X-ray, dermoscopy photo, abdominal CT, brain MRI, ultrasound and fluorescence micrograph, above a grid of six descriptions in which each image's own description is the brightest cell" width="100%"></a>

<sub>Each cell is the probability BiomedCLIP gives a description, among the six, for the image above it. Chest radiograph and gallbladder ultrasound by Mikael Häggström (Wikimedia Commons), dermoscopy ISIC_0000000 (ISIC Archive), brain MRI from <a href="https://openneuro.org/datasets/ds000001">OpenNeuro ds000001</a> and micrograph from the CellProfiler examples, all CC0; abdominal CT from <a href="https://doi.org/10.7937/TCIA.5FNA-0924">HCC-TACE-Seg</a> case HCC_063 (The Cancer Imaging Archive, CC BY 4.0).</sub>

[Model guide](https://medmlx.org/models/biomedclip-mlx/) · [Weights](https://huggingface.co/MedMLX/biomedclip-mlx) · [Original model](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

</div>

| Input | Output |
| :--- | :--- |
| 2D images · PNG, JPEG or TIFF, and text descriptions | Image and text embeddings, and each description's probability per image |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `biomedclip` | 784 MB | 1.26 GB | One 224×224 image and five text prompts |

## Install

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "biomedclip-mlx>=0.1.0"
```

## Run

```python
from biomedclip_mlx import run

result = run(
    image_paths=["chest_xray.png"],
    texts=["chest X-ray", "brain MRI", "histopathology slide"],
    output_dir="out",
)
print(result["details"]["predictions"])
```

Weights download from [`MedMLX/biomedclip-mlx`](https://huggingface.co/MedMLX/biomedclip-mlx)
on first use; `medmlx setup biomedclip` downloads ahead of time. For local weights, pass
`weights_path` as a folder containing `model.safetensors` and `vocab.txt`.

To score several images with one loaded model, use `load_model`. It takes `weights_path` and `precision`;
each `model.run` call takes the other arguments of `run`:

```python
from biomedclip_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(
            image_path=f"{case}.png",
            texts=["normal chest X-ray", "pneumonia"],
            output_dir=f"out/{case}",
        )
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One 2D image; use `image_paths` for several |
| `image_paths` | 8-bit 2D images, RGB or grayscale; 16-bit images raise an error |
| `texts` | Distinct descriptions; each keeps its first 254 WordPiece tokens |
| `output_dir` | Directory for `embeddings.npz` and `summary.json`; created if missing |
| `weights_path` | Optional folder containing `model.safetensors` and `vocab.txt` |
| `precision` | `source-fp32` (default, float32), `tf32` (float32 with TF32 matrix products; Apple M5 or newer) or `fast-bf16` (encoder projections in bfloat16; embeddings, LayerNorms and output heads stay float32) |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |

- **Embeddings:** `embeddings.npz` holds the L2-normalized 512-value `image_embeddings`
  and `text_embeddings` and the model's `logit_scale`. Pass images alone or texts alone to
  embed one side.
- **Scores:** with images and texts, `embeddings.npz` adds `logits` and `probabilities`
  (images × texts). `summary.json` and `details["predictions"]` list each image's top
  description, its probability and the probability of every description.
- **Return value:** `{"outputs": {"embeddings": path, "summary": path}, "artifacts": {...}, "details": {...}}`.
- **Errors:** invalid images or texts raise `InvalidInputError`; missing weights raise
  `AssetNotReadyError`.

### Limits

- **Research use:** Microsoft releases BiomedCLIP for research; its model card advises
  against clinical deployment.
- **Images:** 2D and 8-bit. Window CT or MRI slices and convert 16-bit radiographs to 8-bit
  before passing them.
- **Scores:** probabilities are relative to the descriptions passed. An image that matches
  none of them still gives one a high probability.
- **TF32:** MLX fixes the float32 product mode at a process's first float32 product, so a
  process that ran `tf32` refuses `source-fp32` and `fast-bf16`, and the reverse.

## Use with MedMLX

Use the [MedMLX MCP server](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `biomedclip` from an MCP client. Weights download on first use.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]"
MEDMLX="$(uv tool dir --bin --color never)/medmlx"
mkdir -p "$HOME/medmlx-work"
claude mcp add --scope user medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"
```

For Codex, use `codex mcp add medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"`. Other MCP clients take the same command and arguments. The same install provides the `medmlx` CLI, for example `medmlx describe biomedclip`.

> **For AI agents:** prefer the MedMLX MCP tools (`list_models`, `describe_model`, `model_readiness`, `run_model`, `get_job`) over writing Python against this package.

## License

[Apache-2.0](https://github.com/MedMLX/biomedclip-mlx/blob/v0.1.0/LICENSE). See [third-party notices](https://github.com/MedMLX/biomedclip-mlx/blob/v0.1.0/THIRD_PARTY_NOTICES.md). The BiomedCLIP weights by Microsoft Research are MIT-licensed.
