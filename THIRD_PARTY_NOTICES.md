# Third-Party Notices

This package implements a native Apple Silicon MLX runtime for Microsoft
BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`).

## Microsoft BiomedCLIP

- Original creators: Sheng Zhang, Yanbo Xu, Naoto Usuyama, Jaspreet Bagga,
  Robert Tinn, Sam Preston, Rajesh Rao, Mu Wei, Naveen Valluri, Cliff Wong,
  Matthew Lungren, Tristan Naumann, and Hoifung Poon (Microsoft Research).
- Source checkpoint and vocabulary:
  https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- Publication: *A Multimodal Biomedical Foundation Model Trained from Fifteen
  Million Image-Text Pairs*, NEJM AI 2025 (DOI: 10.1056/AIoa2400640;
  arXiv:2303.00915).
- License: MIT License, reproduced below.

```text
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## OpenCLIP

The architecture, text pooling and projection, image transform and prompt cleaning
follow OpenCLIP (https://github.com/mlfoundations/open_clip), MIT License, Copyright (c)
2012-2021 Gabriel Ilharco, Mitchell Wortsman, Nicholas Carlini, Rohan Taori, Achal Dave,
Vaishaal Shankar, John Miller, Hongseok Namkoong, Hannaneh Hajishirzi, Ali Farhadi,
Ludwig Schmidt. The CLIP image mean and standard deviation come from OpenAI CLIP
(https://github.com/openai/CLIP), MIT License, Copyright (c) 2021 OpenAI.

## Hugging Face Transformers

The BERT basic tokenization and WordPiece helpers in `tokenizer.py` follow
`tokenization_bert.py` from Hugging Face Transformers
(https://github.com/huggingface/transformers), Apache License 2.0, Copyright 2018 The
Google AI Language Team Authors and The HuggingFace Inc. team.

The MedMLX runtime is by Joseph Sandoval and Alfredo Sandoval Jr., under the
Apache License, Version 2.0.
