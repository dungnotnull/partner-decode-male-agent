"""
Audio feature extractor for male partner communication analysis.
Male F0 range: 85-180 Hz. Extracts brevity_index and flat_affect_score
as key male stoicism/withdrawal markers.
Production-grade: full MFCC+delta+delta2, chroma, spectral, F0, wav2vec2,
speech_rate, pause_ratio, brevity_index, flat_affect_score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

MALE_F0_MIN = 85.0
MALE_F0_MAX = 180.0
SAMPLE_RATE = 16000
MFCC_N = 40
HOP_LENGTH = 512
N_FFT = 2048


@dataclass
class AudioFeatures:
    mfcc_mean: np.ndarray           # (40,)
    mfcc_delta: np.ndarray          # (40,)
    mfcc_delta2: np.ndarray        # (40,)
    chroma: np.ndarray              # (12,)
    spectral_centroid: float
    spectral_bandwidth: float
    spectral_rolloff: float
    zcr: float
    rms: float
    f0_mean: float
    f0_std: float
    f0_range: float
    speech_rate_wpm: float
    pause_ratio: float
    brevity_index: float             # speech_frames / total_frames (low = avoidant/brief)
    flat_affect_score: float         # f0_std / (f0_mean + eps) -- near-zero = stoic flatness
    wav2vec2_embedding: Optional[np.ndarray] = None   # (768,) if available
    feature_vector_dim: int = 0
    duration_seconds: float = 0.0
    is_valid: bool = True
    validation_error: str = ""


class AudioAnalyzer:
    """
    Extracts prosodic and paralinguistic features from audio.
    Male-tuned: F0 range 85-180 Hz, brevity_index, flat_affect_score.
    Quality gates: RMS > 0.001, duration > 0.1s, spectral centroid 50-8000 Hz.
    """

    def __init__(self, use_wav2vec2: bool = True):
        self.use_wav2vec2 = use_wav2vec2
        self._hf_manager = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, audio_path: str) -> AudioFeatures:
        """Extract features from an audio file (WAV/MP3/M4A)."""
        try:
            import librosa
        except ImportError:
            return self._fallback_features("librosa not installed")

        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        valid, reason = self.validate_audio(y, sr)
        if not valid:
            return self._fallback_features(reason)

        return self._extract_all(y, sr)

    def extract_from_microphone(self, duration: float = 10.0) -> AudioFeatures:
        """Capture from microphone and extract features."""
        try:
            import sounddevice as sd
        except ImportError:
            return self._fallback_features("sounddevice not installed")

        logger.info("Recording from microphone for %.1f seconds...", duration)
        audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                       channels=1, dtype="float32")
        sd.wait()
        y = audio.flatten()
        logger.info("Microphone capture complete: %.1f seconds", len(y) / SAMPLE_RATE)

        valid, reason = self.validate_audio(y, SAMPLE_RATE)
        if not valid:
            return self._fallback_features(reason)
        return self._extract_all(y, SAMPLE_RATE)

    def to_full_vector(self, features: AudioFeatures) -> np.ndarray:
        """Return concatenated float32 feature vector for classifier input.
        Dimensions: MFCCx3(120) + chroma(12) + scalars(12) [+ wav2vec2(768) if available]."""
        parts = [
            features.mfcc_mean.astype(np.float32),
            features.mfcc_delta.astype(np.float32),
            features.mfcc_delta2.astype(np.float32),
            features.chroma.astype(np.float32),
            np.array([
                features.spectral_centroid,
                features.spectral_bandwidth,
                features.spectral_rolloff,
                features.zcr,
                features.rms,
                features.f0_mean,
                features.f0_std,
                features.f0_range,
                features.speech_rate_wpm,
                features.pause_ratio,
                features.brevity_index,
                features.flat_affect_score,
            ], dtype=np.float32),
        ]
        if self.use_wav2vec2 and features.wav2vec2_embedding is not None:
            parts.append(features.wav2vec2_embedding.astype(np.float32))

        vec = np.concatenate(parts)
        return vec

    def validate_audio(self, y: np.ndarray, sr: int) -> tuple:
        """3-gate quality check: RMS, duration, spectral centroid range."""
        try:
            import librosa
        except ImportError:
            return False, "librosa not installed"

        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms < 0.001:
            return False, f"RMS too low ({rms:.6f} < 0.001) -- check microphone"

        duration = len(y) / sr
        if duration < 0.1:
            return False, f"Audio too short ({duration:.3f}s < 0.1s)"

        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        if not (50.0 <= centroid <= 8000.0):
            return False, f"Spectral centroid out of range ({centroid:.0f} Hz)"

        return True, ""

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_all(self, y: np.ndarray, sr: int) -> AudioFeatures:
        import librosa

        # --- MFCC 40-coeff + delta + delta-delta (120 dims) ---
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=MFCC_N, n_fft=N_FFT, hop_length=HOP_LENGTH)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)
        mfcc_d = np.mean(mfcc_delta, axis=1).astype(np.float32)
        mfcc_d2 = np.mean(mfcc_delta2, axis=1).astype(np.float32)

        # --- Chroma (12 dims) ---
        chroma = np.mean(
            librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH),
            axis=1
        ).astype(np.float32)

        # --- Spectral features (4 + ZCR + RMS = 6 scalar dims) ---
        sc = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_LENGTH)))
        sb = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP_LENGTH)))
        sr_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP_LENGTH)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)))
        rms = float(np.sqrt(np.mean(y ** 2)))

        # --- F0 (male range 85-180 Hz): mean, std, range (3 dims) ---
        f0_mean, f0_std, f0_range = self._compute_f0_male(y, sr)

        # --- Temporal / behavioural features (3 dims) ---
        speech_rate, pause_ratio, brevity_index = self._compute_temporal_features(y, sr)

        # --- Flat affect score (stoicism marker) ---
        flat_affect = float(f0_std / (f0_mean + 1e-6)) if f0_mean > 0 else 0.5

        # --- wav2vec2 768-dim embedding (optional) ---
        wav2vec2_emb = None
        if self.use_wav2vec2:
            wav2vec2_emb = self._extract_wav2vec2(y, sr)

        # --- Build feature object ---
        features = AudioFeatures(
            mfcc_mean=mfcc_mean,
            mfcc_delta=mfcc_d,
            mfcc_delta2=mfcc_d2,
            chroma=chroma,
            spectral_centroid=sc,
            spectral_bandwidth=sb,
            spectral_rolloff=sr_rolloff,
            zcr=zcr,
            rms=rms,
            f0_mean=f0_mean,
            f0_std=f0_std,
            f0_range=f0_range,
            speech_rate_wpm=speech_rate,
            pause_ratio=pause_ratio,
            brevity_index=brevity_index,
            flat_affect_score=flat_affect,
            wav2vec2_embedding=wav2vec2_emb,
            duration_seconds=float(len(y) / sr),
            is_valid=True,
        )
        vec = self.to_full_vector(features)
        features.feature_vector_dim = len(vec)
        return features

    def _compute_f0_male(self, y: np.ndarray, sr: int) -> tuple:
        """pyin F0 estimation with male vocal range (85-180 Hz)."""
        try:
            import librosa
            f0, voiced_flag, _ = librosa.pyin(
                y, fmin=MALE_F0_MIN, fmax=MALE_F0_MAX,
                sr=sr, hop_length=HOP_LENGTH
            )
            voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
            if len(voiced_f0) == 0:
                return 0.0, 0.0, 0.0
            return float(np.mean(voiced_f0)), float(np.std(voiced_f0)), float(np.ptp(voiced_f0))
        except Exception:
            return 0.0, 0.0, 0.0

    def _compute_temporal_features(self, y: np.ndarray, sr: int) -> tuple:
        """Compute speech_rate_wpm, pause_ratio, brevity_index via energy-based VAD."""
        try:
            frame_len = int(0.025 * sr)
            hop = int(0.010 * sr)
            energy = np.array([
                np.sum(y[i:i + frame_len] ** 2)
                for i in range(0, len(y) - frame_len, hop)
            ])
            threshold = np.percentile(energy, 30)
            speech_frames = np.sum(energy > threshold)
            total_frames = len(energy)
            brevity_index = float(speech_frames / total_frames) if total_frames > 0 else 0.5
            pause_ratio = 1.0 - brevity_index

            duration_s = len(y) / sr
            speech_duration = brevity_index * duration_s
            # Approximate WPM: average syllable rate ~ 4 syllables/sec, ~1.5 syllables/word
            approx_syllables = speech_duration * 4.0
            approx_words = approx_syllables / 1.5
            speech_rate_wpm = (approx_words / duration_s * 60.0) if duration_s > 0 else 0.0

            return float(speech_rate_wpm), float(pause_ratio), float(brevity_index)
        except Exception:
            return 120.0, 0.3, 0.7

    def _extract_wav2vec2(self, y: np.ndarray, sr: int) -> Optional[np.ndarray]:
        """Extract 768-dim wav2vec2-base embedding."""
        try:
            if self._hf_manager is None:
                import sys
                sys.path.insert(0, str(Path(__file__).parent.parent.parent))
                from tools.hf_model_manager import HFModelManager
                self._hf_manager = HFModelManager()
            return self._hf_manager.extract_wav2vec2(y, sr)
        except Exception as exc:
            logger.debug("wav2vec2 unavailable: %s", exc)
            return None

    def _fallback_features(self, reason: str = "") -> AudioFeatures:
        """Return zero-filled features with is_valid=False for graceful degradation."""
        return AudioFeatures(
            mfcc_mean=np.zeros(MFCC_N, dtype=np.float32),
            mfcc_delta=np.zeros(MFCC_N, dtype=np.float32),
            mfcc_delta2=np.zeros(MFCC_N, dtype=np.float32),
            chroma=np.zeros(12, dtype=np.float32),
            spectral_centroid=0.0,
            spectral_bandwidth=0.0,
            spectral_rolloff=0.0,
            zcr=0.0,
            rms=0.0,
            f0_mean=0.0,
            f0_std=0.0,
            f0_range=0.0,
            speech_rate_wpm=0.0,
            pause_ratio=0.5,
            brevity_index=0.5,
            flat_affect_score=0.5,
            is_valid=False,
            validation_error=reason,
        )
