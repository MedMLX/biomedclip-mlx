# biomedclip-mlx

Native MLX runtime for Microsoft BiomedCLIP (ViT-B/16 + PubMedBERT-256).

## Hard rules

- Pure MLX on Metal at runtime; never import PyTorch, `open_clip` or `transformers` inside `src/biomedclip_mlx`.
- Load converted SafeTensors (`model.safetensors`) and `vocab.txt` only.
- Pyright strict mode with zero warnings and zero `Any`.

## Checks

```sh
.venv/bin/python -m ruff check src tests
PYRIGHT_PYTHON_NODEJS_WHEEL=0 PYRIGHT_PYTHON_GLOBAL_NODE=1 .venv/bin/python -m pyright --pythonpath .venv/bin/python --warnings
.venv/bin/python -m pytest -q
```
