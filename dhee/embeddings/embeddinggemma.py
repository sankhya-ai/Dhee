"""EmbeddingGemma 2 (text) — Dhee's local embedder: no key, no server, no GPU.

Google DeepMind's EmbeddingGemma 2 is a multimodal model; Dhee loads only its
270M text part, as the community ONNX export (``onnx-community/embeddinggemma-2-ONNX``),
and runs it with onnxruntime on the CPU. The 8-bit build is 314 MB and lands in
a shared cache the first time it is needed (``dhee models download gemma``
fetches it ahead of time). Install with ``pip install 'dhee[gemma]'``.

Retrieval is asymmetric, as the model was trained: a search is embedded as a
query (``task: search result | query: …``), everything stored as a document
(``title: none | text: …``). Vectors are 768-d; Matryoshka truncation to
512, 256 or 128 trades a little quality for storage (``embedding_dims``).

The revision is pinned, so every install embeds into the same space.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

from dhee.embeddings.base import BaseEmbedder

logger = logging.getLogger(__name__)

REPO = "onnx-community/embeddinggemma-2-ONNX"
REVISION = "daa72c51243991dfcaf9f9137d2c573d8f7790c0"
MODEL_ID = "embeddinggemma-2"

#: Weight builds of the text model, by quality: ``q8`` is the default.
VARIANTS: Dict[str, str] = {
    "q8": "model_quantized",  # int8, 314 MB — near full quality
    "q4": "model_q4f16",  # 4-bit, 157 MB — smallest
    "fp16": "model_fp16",  # 542 MB
    "fp32": "model",  # 1.08 GB — the reference
}
DEFAULT_VARIANT = "q8"
NATIVE_DIMS = 768
MATRYOSHKA_DIMS = (768, 512, 256, 128)

QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "

#: The model reads 8K tokens; memories are short, and a bound keeps a stray
#: huge input from costing seconds.
DEFAULT_MAX_TOKENS = 2048
_BATCH = 16
_MEDIA_INPUTS = ("image_features", "video_features", "audio_features")


class EmbeddingGemmaUnavailable(RuntimeError):
    """The model cannot run here: its packages or its files are missing."""


def models_dir(config: Optional[dict] = None) -> Path:
    """Where downloaded models live, shared by every Dhee data directory."""
    explicit = (config or {}).get("cache_dir") or os.environ.get("DHEE_MODELS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "dhee" / "models"


def model_dir(config: Optional[dict] = None) -> Path:
    return models_dir(config) / MODEL_ID / REVISION


def _files(variant: str) -> List[str]:
    name = VARIANTS[variant]
    return ["tokenizer.json", f"onnx/{name}.onnx", f"onnx/{name}.onnx_data"]


def _variant(config: Optional[dict]) -> str:
    variant = str((config or {}).get("variant") or os.environ.get("DHEE_GEMMA_VARIANT") or DEFAULT_VARIANT)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown EmbeddingGemma variant {variant!r}; choose one of {', '.join(VARIANTS)}")
    return variant


def dependencies_installed() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return True


def is_downloaded(config: Optional[dict] = None) -> bool:
    root = model_dir(config)
    return all((root / name).is_file() for name in _files(_variant(config)))


def is_available(config: Optional[dict] = None) -> bool:
    """Whether embedding can start right now, without a download."""
    return dependencies_installed() and is_downloaded(config)


def download(
    config: Optional[dict] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> Path:
    """Fetch the model files that are missing; returns the model directory.

    Each file is written beside its target and renamed into place when whole,
    so an interrupted download never leaves a file that looks complete.
    ``progress(name, done_bytes, total_bytes)`` is called as bytes arrive.
    """
    import requests

    if os.environ.get("DHEE_OFFLINE") or os.environ.get("HF_HUB_OFFLINE"):
        raise EmbeddingGemmaUnavailable("EmbeddingGemma 2 is not downloaded, and downloads are off (DHEE_OFFLINE/HF_HUB_OFFLINE).")
    root = model_dir(config)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name in _files(_variant(config)):
        target = root / name
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}.part")
        url = f"{endpoint}/{REPO}/resolve/{REVISION}/{name}"
        logger.info("Downloading %s", url)
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length") or 0)
                done = 0
                with open(partial, "wb") as out:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(name, done, total)
            if total and partial.stat().st_size != total:
                raise EmbeddingGemmaUnavailable(f"{name} arrived incomplete ({partial.stat().st_size} of {total} bytes)")
            os.replace(partial, target)
        except Exception as error:
            partial.unlink(missing_ok=True)
            if isinstance(error, EmbeddingGemmaUnavailable):
                raise
            raise EmbeddingGemmaUnavailable(f"Could not download {name}: {error}") from error
    return root


class EmbeddingGemmaEmbedder(BaseEmbedder):
    """EmbeddingGemma 2's text model on onnxruntime.

    Config: ``embedding_dims`` (768, 512, 256 or 128), ``variant`` (q8, q4,
    fp16, fp32), ``cache_dir``, ``max_tokens``, ``threads``, and
    ``auto_download`` (default True: fetch the model on first use).
    """

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        dims = int(self.config.get("embedding_dims") or NATIVE_DIMS)
        if dims not in MATRYOSHKA_DIMS:
            raise ValueError(f"EmbeddingGemma 2 embeds at {', '.join(map(str, MATRYOSHKA_DIMS))} dimensions, not {dims}")
        self.dims = dims
        self.variant = _variant(self.config)
        self.max_tokens = int(self.config.get("max_tokens") or DEFAULT_MAX_TOKENS)
        self._session = None
        self._tokenizer = None
        self._media: Dict[str, object] = {}
        self._lock = threading.Lock()

    # ----- loading ------------------------------------------------------------

    def _ensure(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not dependencies_installed():
                raise EmbeddingGemmaUnavailable("EmbeddingGemma 2 needs onnxruntime and tokenizers: pip install 'dhee[gemma]'")
            if not is_downloaded(self.config):
                if not self.config.get("auto_download", True):
                    raise EmbeddingGemmaUnavailable("EmbeddingGemma 2 is not downloaded: run `dhee models download gemma`")
                download(self.config)
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            root = model_dir(self.config)
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=self.max_tokens)
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(self.config.get("threads") or min(4, os.cpu_count() or 1))
            options.log_severity_level = 3
            session = ort.InferenceSession(
                str(root / "onnx" / f"{VARIANTS[self.variant]}.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            # The export is multimodal: text-only runs pass empty media tensors.
            names = {i.name for i in session.get_inputs()}
            self._media = {name: np.zeros((0, 512), np.float32) for name in _MEDIA_INPUTS if name in names}
            self._tokenizer = tokenizer
            self._session = session
            logger.info("EmbeddingGemma 2 (%s, %dd) loaded from %s", self.variant, self.dims, root)

    # ----- embedding ----------------------------------------------------------

    def _prefix(self, memory_action: Optional[str]) -> str:
        return QUERY_PREFIX if memory_action == "search" else DOCUMENT_PREFIX

    def _run(self, texts: List[str]) -> List[List[float]]:
        import numpy as np

        encodings = self._tokenizer.encode_batch(texts)
        width = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(encodings), width), np.int64)
        mask = np.zeros_like(ids)
        for row, encoding in enumerate(encodings):
            ids[row, : len(encoding.ids)] = encoding.ids
            mask[row, : len(encoding.ids)] = 1
        feeds = {"input_ids": ids, "attention_mask": mask, **self._media}
        (vectors,) = self._session.run(["sentence_embedding"], feeds)
        vectors = vectors[:, : self.dims]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1.0, norms)
        return vectors.astype(np.float32).tolist()

    def embed(self, text: str, memory_action: Optional[str] = None) -> List[float]:
        return self.embed_batch([text], memory_action=memory_action)[0]

    def embed_batch(self, texts: List[str], memory_action: Optional[str] = None) -> List[List[float]]:
        if not texts:
            return []
        self._ensure()
        prefix = self._prefix(memory_action)
        prepared = [prefix + ((text or "").strip() or " ") for text in texts]
        # Similar lengths batch together, so little of each batch is padding.
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
        out: List[Optional[List[float]]] = [None] * len(prepared)
        for start in range(0, len(order), _BATCH):
            chunk = order[start : start + _BATCH]
            for index, vector in zip(chunk, self._run([prepared[i] for i in chunk])):
                out[index] = vector
        return out  # type: ignore[return-value]
