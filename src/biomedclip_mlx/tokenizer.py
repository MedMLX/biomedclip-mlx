"""Pure-Python BERT WordPiece tokenizer matching BiomedCLIP's open_clip text pipeline.

open_clip's ``HFTokenizer`` cleans each prompt (``ftfy.fix_text``, two rounds of HTML
unescaping, whitespace collapsing) before the uncased BERT tokenizer splits special tokens,
normalizes, pre-tokenizes and applies WordPiece. The helpers below follow Hugging Face
Transformers' ``BasicTokenizer`` and ``WordpieceTokenizer`` (Apache-2.0).
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import ftfy
from medmlx_core.errors import AssetNotReadyError, InvalidInputError

CONTEXT_LENGTH = 256
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
# Special tokens are matched case-sensitively on the cleaned text before normalization.
_SPECIAL_SPLIT = re.compile("(" + "|".join(re.escape(token) for token in SPECIAL_TOKENS) + ")")


def _open_clip_clean(text: str) -> str:
    """Apply open_clip's ``whitespace`` clean function."""
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return " ".join(text.split()).strip()


def _is_whitespace(char: str) -> bool:
    return char in (" ", "\t", "\n", "\r") or unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    if char in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(char).startswith("C")


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    if (33 <= code <= 47) or (58 <= code <= 64) or (91 <= code <= 96) or (123 <= code <= 126):
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(code: int) -> bool:
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0x20000 <= code <= 0x2A6DF)
        or (0x2A700 <= code <= 0x2B73F)
        or (0x2B740 <= code <= 0x2B81F)
        or (0x2B820 <= code <= 0x2CEAF)
        or (0xF900 <= code <= 0xFAFF)
        or (0x2F800 <= code <= 0x2FA1F)
    )


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn"
    )


def _clean_text(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0 or code == 0xFFFD or _is_control(ch):
            continue
        out.append(" " if _is_whitespace(ch) else ch)
    return "".join(out)


def _pad_chinese(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if _is_chinese_char(ord(ch)):
            out.extend((" ", ch, " "))
        else:
            out.append(ch)
    return "".join(out)


def _split_punctuation(token: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    for ch in token:
        if _is_punctuation(ch):
            if current:
                parts.append("".join(current))
                current = []
            parts.append(ch)
        else:
            current.append(ch)
    if current:
        parts.append("".join(current))
    return parts


class WordPieceTokenizer:
    """Uncased BERT WordPiece tokenizer matching BiomedCLIP's PubMedBERT vocabulary."""

    def __init__(self, vocab_path: Path, *, context_length: int = CONTEXT_LENGTH) -> None:
        if not vocab_path.is_file():
            raise AssetNotReadyError(f"BiomedCLIP vocabulary file is missing: {vocab_path}")
        vocab: dict[str, int] = {}
        for idx, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
            vocab[line.rstrip("\r\n")] = idx
        for special in SPECIAL_TOKENS:
            if special not in vocab:
                raise AssetNotReadyError(f"BiomedCLIP vocabulary is missing {special}")
        self._vocab = vocab
        self.pad_id = vocab["[PAD]"]
        self.unk_id = vocab["[UNK]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]
        self.context_length = context_length

    def _wordpiece(self, token: str) -> list[int]:
        if len(token) > 100:
            return [self.unk_id]
        ids: list[int] = []
        start = 0
        while start < len(token):
            end = len(token)
            matched: int | None = None
            while start < end:
                piece = token[start:end] if start == 0 else f"##{token[start:end]}"
                if piece in self._vocab:
                    matched = self._vocab[piece]
                    break
                end -= 1
            if matched is None:
                return [self.unk_id]
            ids.append(matched)
            start = end
        return ids

    def encode_one(self, text: str) -> list[int]:
        """Encode one prompt to ``[CLS] ... [SEP]`` padded or truncated to ``context_length``."""
        if not isinstance(cast(object, text), str):
            raise InvalidInputError("Each text prompt must be a string")
        token_ids: list[int] = []
        for segment in _SPECIAL_SPLIT.split(_open_clip_clean(text)):
            if segment in SPECIAL_TOKENS:
                token_ids.append(self._vocab[segment])
                continue
            for raw in _pad_chinese(_clean_text(segment)).split():
                lowered = _strip_accents(raw.lower())
                for piece in _split_punctuation(lowered):
                    token_ids.extend(self._wordpiece(piece))
        max_body = self.context_length - 2
        body = token_ids[:max_body]
        seq = [self.cls_id, *body, self.sep_id]
        if len(seq) < self.context_length:
            seq.extend([self.pad_id] * (self.context_length - len(seq)))
        return seq

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode a non-empty sequence of text prompts to fixed-length token ID lists."""
        if isinstance(texts, str) or not texts:
            raise InvalidInputError("texts must be a non-empty sequence of strings")
        return [self.encode_one(prompt) for prompt in texts]
