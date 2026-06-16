"""
HuggingFace model manager — singleton, lazy-load, 600s idle unload.
Models: wav2vec2-base, emotion-distilroberta, whisper-large-v3,
        bge-large-en-v1.5, bge-reranker-large, bart-large-cnn.
TF-IDF fallback encode when HF unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL_IDS = {
    "wav2vec2": "facebook/wav2vec2-base",
    "emotion": "j-hartmann/emotion-english-distilroberta-base",
    "whisper": "openai/whisper-large-v3",
    "bge_large": "BAAI/bge-large-en-v1.5",
    "bge_reranker": "BAAI/bge-reranker-large",
    "bart_cnn": "facebook/bart-large-cnn",
}

IDLE_TIMEOUT = 600  # seconds before unloading model


class HFModelManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._models = {}
                inst._timers = {}
                inst._device = inst._detect_device()
                cls._instance = inst
        return cls._instance

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, key: str):
        if key in self._models:
            self._reset_idle_timer(key)
            return self._models[key]

        model_id = MODEL_IDS.get(key, "")
        try:
            if key == "bge_large":
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(model_id, device=self._device)
            elif key == "bge_reranker":
                from sentence_transformers import CrossEncoder
                model = CrossEncoder(model_id, device=self._device)
            elif key == "bart_cnn":
                from transformers import pipeline
                model = pipeline("summarization", model=model_id, device=0 if self._device == "cuda" else -1)
            elif key == "wav2vec2":
                from transformers import Wav2Vec2Processor, Wav2Vec2Model
                processor = Wav2Vec2Processor.from_pretrained(model_id)
                wav_model = Wav2Vec2Model.from_pretrained(model_id)
                if self._device == "cuda":
                    wav_model = wav_model.cuda()
                model = (processor, wav_model)
            elif key == "emotion":
                from transformers import pipeline
                model = pipeline("text-classification", model=model_id,
                                 device=0 if self._device == "cuda" else -1,
                                 top_k=None)
            elif key == "whisper":
                from transformers import pipeline
                model = pipeline("automatic-speech-recognition", model=model_id,
                                 device=0 if self._device == "cuda" else -1,
                                 return_timestamps=True)
            else:
                return None

            self._models[key] = model
            self._reset_idle_timer(key)
            logger.info("Loaded HF model: %s (%s)", model_id, self._device)
            return model

        except Exception as exc:
            logger.warning("Failed to load %s: %s", model_id, exc)
            return None

    def _reset_idle_timer(self, key: str):
        if key in self._timers:
            self._timers[key].cancel()
        timer = threading.Timer(IDLE_TIMEOUT, self._unload_model, args=[key])
        timer.daemon = True
        timer.start()
        self._timers[key] = timer

    def _unload_model(self, key: str):
        if key in self._models:
            del self._models[key]
            logger.info("Unloaded idle model: %s", key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_wav2vec2(self, y: np.ndarray, sr: int) -> Optional[np.ndarray]:
        model = self._load_model("wav2vec2")
        if model is None:
            return self._tfidf_fallback_encode(["audio_embedding"])[0]
        try:
            import torch
            processor, wav_model = model
            if sr != 16000:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
            if self._device == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                outputs = wav_model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
            return emb.astype(np.float32)
        except Exception as exc:
            logger.debug("wav2vec2 inference error: %s", exc)
            return None

    def extract_emotion_from_text(self, text: str) -> tuple[str, float]:
        """Returns (emotion_label, confidence)."""
        model = self._load_model("emotion")
        if model is None:
            return "neutral", 0.5
        try:
            results = model(text[:512])
            if results and isinstance(results[0], list):
                top = max(results[0], key=lambda x: x["score"])
            else:
                top = max(results, key=lambda x: x["score"])
            return top["label"], float(top["score"])
        except Exception as exc:
            logger.debug("Emotion inference error: %s", exc)
            return "neutral", 0.5

    def transcribe(self, audio_path: str) -> dict:
        """Returns {"text": ..., "chunks": [...word timestamps...]}"""
        model = self._load_model("whisper")
        if model is None:
            return {"text": "", "chunks": []}
        try:
            result = model(audio_path, return_timestamps="word")
            return {"text": result.get("text", ""), "chunks": result.get("chunks", [])}
        except Exception as exc:
            logger.debug("Whisper transcription error: %s", exc)
            return {"text": "", "chunks": []}

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        model = self._load_model("bge_large")
        if model is None:
            return self._tfidf_fallback_encode(texts)
        try:
            embs = model.encode(texts, normalize_embeddings=True)
            return np.array(embs, dtype=np.float32)
        except Exception as exc:
            logger.debug("BGE encode error: %s", exc)
            return self._tfidf_fallback_encode(texts)

    def encode_batch(self, texts: List[str], batch_size: int = 32) -> Optional[np.ndarray]:
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            emb = self.encode(batch)
            if emb is not None:
                results.append(emb)
        if not results:
            return None
        return np.vstack(results)

    def rerank(self, query: str, passages: List[str], top_k: int = 5) -> List[tuple]:
        model = self._load_model("bge_reranker")
        if model is None:
            return self._heuristic_rerank(query, passages, top_k)
        try:
            pairs = [(query, p) for p in passages]
            scores = model.predict(pairs)
            ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
            return ranked[:top_k]
        except Exception as exc:
            logger.debug("Rerank error: %s", exc)
            return self._heuristic_rerank(query, passages, top_k)

    def summarize(self, text: str, max_length: int = 150) -> str:
        model = self._load_model("bart_cnn")
        if model is None:
            return self._extractive_summary_fallback(text, max_length)
        try:
            if len(text.split()) < 30:
                return text
            results = model(text[:1024], max_length=max_length, min_length=30, do_sample=False)
            return results[0]["summary_text"] if results else ""
        except Exception as exc:
            logger.debug("BART summarise error: %s", exc)
            return self._extractive_summary_fallback(text, max_length)

    def preload(self, keys: Optional[List[str]] = None):
        for key in (keys or list(MODEL_IDS.keys())):
            self._load_model(key)

    # ------------------------------------------------------------------
    # Fallback methods
    # ------------------------------------------------------------------

    def _tfidf_fallback_encode(self, texts: List[str], dim: int = 768) -> np.ndarray:
        """Deterministic TF-IDF-style fallback embedding."""
        result = []
        for text in texts:
            words = text.lower().split()
            vec = np.zeros(dim, dtype=np.float32)
            for word in words:
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                idx = h % dim
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            result.append(vec)
        return np.array(result, dtype=np.float32)

    def _heuristic_rerank(self, query: str, passages: List[str], top_k: int) -> List[tuple]:
        query_words = set(query.lower().split())
        scored = []
        for p in passages:
            p_words = set(p.lower().split())
            overlap = len(query_words & p_words) / (len(query_words) + 1e-6)
            scored.append((p, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _extractive_summary_fallback(self, text: str, max_chars: int = 400) -> str:
        sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20]
        if not sentences:
            return text[:max_chars]
        summary = sentences[0]
        for sent in sentences[1:]:
            if len(summary) + len(sent) < max_chars:
                summary += ". " + sent
            else:
                break
        return summary[:max_chars]
