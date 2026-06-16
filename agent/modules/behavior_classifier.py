"""
Male partner behavior classifier -- 8 communication pattern classes.
Heuristic + SVM ensemble with Gottman/Attachment/MRNI-R framework scoring.
Incongruence detection: 20 INCONGRUENCE_PHRASES + prosodic mismatch.
Emotion text classification via distilroberta (lazy-loaded).
Safety gate: distress > 0.80 triggers counseling recommendation.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

BEHAVIOR_LABELS = [
    "stonewalling",
    "emotional_masking",
    "humor_deflection",
    "action_orientation",
    "withdrawal_avoidance",
    "active_engagement",
    "solution_offering",
    "emotional_openness",
]

INCONGRUENCE_PHRASES = [
    "i'm fine", "i'm okay", "whatever", "doesn't matter", "i don't care",
    "no i'm good", "i'm not angry", "forget it", "it's nothing", "never mind",
    "i'm not upset", "i'm not bothered", "drop it", "just leave it", "i said i'm fine",
    "don't worry about it", "it's fine", "nothing's wrong", "i'm not stressed", "no problem",
]

# Mapping from distilroberta emotion labels to behavioral signal weights
# distilroberta labels: anger, disgust, fear, joy, neutral, sadness, surprise
EMOTION_TO_BEHAVIOR_WEIGHTS = {
    "anger":        {"stonewalling": 0.15, "emotional_masking": 0.10, "action_orientation": 0.05},
    "disgust":      {"stonewalling": 0.10, "withdrawal_avoidance": 0.10},
    "fear":         {"emotional_masking": 0.10, "withdrawal_avoidance": 0.15},
    "joy":          {"humor_deflection": 0.20, "active_engagement": 0.10, "emotional_openness": 0.05},
    "neutral":      {"stonewalling": 0.10, "emotional_masking": 0.15},
    "sadness":      {"emotional_masking": 0.10, "withdrawal_avoidance": 0.10, "emotional_openness": 0.05},
    "surprise":     {"active_engagement": 0.10, "emotional_openness": 0.10},
}

BEHAVIOR_DESCRIPTIONS = {
    "stonewalling": (
        "Your partner has gone silent or shut down. This is most likely a "
        "physiological flooding response \u2014 his nervous system is overwhelmed. "
        "Gottman research shows 80% of stonewallers are male. He\u2019s not rejecting "
        "you \u2014 he needs 20\u201330 minutes to physiologically calm before re-engaging."
    ),
    "emotional_masking": (
        "His words say one thing but his vocal tone and facial cues suggest "
        "another. He may be protecting himself (and you) from emotional "
        "vulnerability. Male socialisation often teaches men to mask distress. "
        "This is not deception \u2014 it\u2019s a learned protective response."
    ),
    "humor_deflection": (
        "He\u2019s using humour to step back from an emotionally intense moment. "
        "This is a coping strategy, not dismissal. Kuiper & Martin research shows "
        "humour serves as a social buffer when men feel emotionally exposed. "
        "Acknowledge the joke, then gently return to the topic with safety."
    ),
    "action_orientation": (
        "He moved quickly to problem-solving mode. This reflects his way of "
        "showing care \u2014 \u2018I want to fix this for you.\u2019 John Gray\u2019s research on "
        "male-female communication differences shows men express love through "
        "action. He may need gentle redirection: \u2018I don\u2019t need a solution yet \u2014 "
        "I just need you to hear me.\u2019"
    ),
    "withdrawal_avoidance": (
        "He\u2019s pulling back or changing the topic. Attachment research shows "
        "avoidant-style individuals distance when emotional intensity rises. "
        "This is a self-protective mechanism, not indifference. Creating a "
        "low-stakes invitation to re-engage often works better than pursuit."
    ),
    "active_engagement": (
        "He is fully present \u2014 responsive, asking questions, and tracking the "
        "conversation closely. This is secure engagement. Gottman calls this "
        "\u2018turning toward\u2019 \u2014 a core predictor of relationship health."
    ),
    "solution_offering": (
        "He\u2019s offering concrete help after acknowledging your feelings. This "
        "combines empathy with action \u2014 an evolved form of care that integrates "
        "emotional validation with problem-solving. This is a strength."
    ),
    "emotional_openness": (
        "He is voluntarily sharing emotional content and showing vulnerability. "
        "Per Bren\u00e9 Brown and Relational Life Therapy research, this represents "
        "significant psychological safety and trust in the relationship. "
        "Honour this openness \u2014 it took courage."
    ),
    "uncertain": (
        "The communication pattern is unclear from the available signals. "
        "Try providing a longer audio sample or text description for a more "
        "confident interpretation."
    ),
}


@dataclass
class FrameworkScores:
    gottman_stonewalling: float = 0.0
    gottman_defensiveness: float = 0.0
    gottman_contempt: float = 0.0
    gottman_risk: float = 0.0           # composite Four Horsemen risk
    attachment_style: str = "unknown"
    attachment_avoidant: float = 0.0
    attachment_secure: float = 0.0
    mrni_restrictive_emotionality: float = 0.0  # 0=expressive, 1=highly restrictive
    rlt_covert_distress: float = 0.0   # Relational Life Therapy covert depression marker


@dataclass
class ClassificationResult:
    behavior_label: str
    confidence: float
    secondary_label: str
    secondary_confidence: float
    all_probabilities: Dict[str, float]
    framework_scores: FrameworkScores
    incongruence_score: float
    incongruence_phrase: str
    safety_gate_triggered: bool
    model_used: str = "ensemble"
    has_wav2vec2: bool = False
    emotion_label: str = "unknown"
    emotion_confidence: float = 0.0


class HeuristicClassifier:
    """Rule-based classifier using acoustic threshold patterns for 8 male classes."""

    def classify(self, audio, visual=None, text: Optional[str] = None) -> Dict[str, float]:
        probs = {label: 0.0 for label in BEHAVIOR_LABELS}

        if not audio.is_valid:
            probs["uncertain"] = 1.0
            return probs

        fa = audio.flat_affect_score
        brevity = audio.brevity_index
        pause = audio.pause_ratio
        rms = audio.rms
        f0_std = audio.f0_std
        f0_mean = audio.f0_mean
        speech_rate = audio.speech_rate_wpm

        # stonewalling: high flat affect, very brief, very high pause ratio
        if fa < 0.05 and brevity < 0.35 and pause > 0.65:
            probs["stonewalling"] += 0.7
        elif fa < 0.08 and brevity < 0.45:
            probs["stonewalling"] += 0.4

        # emotional_masking: low F0 variability, mid RMS, not brief
        if fa < 0.07 and rms > 0.01 and brevity > 0.4:
            probs["emotional_masking"] += 0.5
        if f0_std < 5.0 and rms > 0.015:
            probs["emotional_masking"] += 0.3

        # humor_deflection: higher F0 variability, faster speech, high RMS
        if f0_std > 15.0 and speech_rate > 150 and rms > 0.02:
            probs["humor_deflection"] += 0.5
        if speech_rate > 170 and fa > 0.15:
            probs["humor_deflection"] += 0.3

        # action_orientation: faster speech, mid pause, moderate F0 std
        if speech_rate > 140 and 0.3 < brevity < 0.7 and 8.0 < f0_std < 20.0:
            probs["action_orientation"] += 0.5
        if speech_rate > 120 and pause < 0.4:
            probs["action_orientation"] += 0.2

        # withdrawal_avoidance: brief, mid pause, low-moderate F0
        if brevity < 0.5 and 0.4 < pause < 0.7 and fa < 0.12:
            probs["withdrawal_avoidance"] += 0.4
        if speech_rate < 100 and brevity < 0.55 and pause > 0.45:
            probs["withdrawal_avoidance"] += 0.3

        # active_engagement: normal F0 variability, moderate brevity, moderate speech rate
        if 10.0 < f0_std < 25.0 and 0.5 < brevity < 0.8 and 100 < speech_rate < 160:
            probs["active_engagement"] += 0.5
        if rms > 0.02 and brevity > 0.55:
            probs["active_engagement"] += 0.2

        # solution_offering: clear speech, moderate pace, good energy
        if rms > 0.025 and 110 < speech_rate < 155 and brevity > 0.55:
            probs["solution_offering"] += 0.4
        if f0_std > 12.0 and brevity > 0.6:
            probs["solution_offering"] += 0.2

        # emotional_openness: high F0 variability, slower pace, higher RMS
        if f0_std > 20.0 and 80 < speech_rate < 140 and rms > 0.02:
            probs["emotional_openness"] += 0.5
        if fa > 0.18 and brevity > 0.55:
            probs["emotional_openness"] += 0.2

        # Text signal boost
        if text:
            text_lower = text.lower()
            if any(p in text_lower for p in ["i'm fine", "whatever", "drop it", "forget it"]):
                probs["stonewalling"] += 0.15
                probs["emotional_masking"] += 0.15
            if any(w in text_lower for w in ["fix", "solution", "just do", "here's what", "we should"]):
                probs["action_orientation"] += 0.2
            if any(w in text_lower for w in ["feel", "feeling", "worried", "scared", "miss", "love"]):
                probs["emotional_openness"] += 0.3
            if any(w in text_lower for w in ["haha", "lol", "kidding", "joking", "funny"]):
                probs["humor_deflection"] += 0.25
            if any(w in text_lower for w in ["leave", "whatever", "not now", "later", "busy"]):
                probs["withdrawal_avoidance"] += 0.2
            if any(w in text_lower for w in ["listen", "understand", "hear", "really", "together"]):
                probs["active_engagement"] += 0.2

        # Visual boost
        if visual is not None and visual.available:
            supp = visual.suppression_score
            if supp > 0.6:
                probs["emotional_masking"] += supp * 0.3
                probs["stonewalling"] += supp * 0.2
            eye = visual.eye_contact_score
            if eye > 0.6:
                probs["active_engagement"] += eye * 0.15
            if visual.microexpression_detected:
                # Microexpressions leak genuine emotion; boost detection of masked patterns
                micro_aus = visual.microexpression_aus or {}
                if micro_aus.get("AU1", 0) > 0.3:  # inner brow raise = concern
                    probs["emotional_masking"] += 0.15
                if micro_aus.get("AU15", 0) > 0.3:  # lip corner depress = sadness
                    probs["emotional_openness"] += 0.1
                    probs["withdrawal_avoidance"] += 0.1

        # Normalize
        total = sum(probs.values())
        if total <= 0:
            probs["uncertain"] = 1.0
            return probs
        for k in probs:
            probs[k] /= total
        return probs


class SVMClassifier:
    """SVC RBF + StandardScaler. Lazy-loaded from disk. train_from_directory for supervised training."""

    MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "svm_male_behavior.pkl"

    def __init__(self):
        self._model = None
        self._scaler = None

    def _load(self):
        if self._model is None and self.MODEL_PATH.exists():
            try:
                with open(self.MODEL_PATH, "rb") as f:
                    bundle = pickle.load(f)
                self._model = bundle["model"]
                self._scaler = bundle["scaler"]
                logger.info("SVM model loaded from %s", self.MODEL_PATH)
            except Exception as exc:
                logger.debug("SVM load failed: %s", exc)

    def classify(self, feature_vector: np.ndarray) -> Dict[str, float]:
        self._load()
        if self._model is None or self._scaler is None:
            return {}
        try:
            x = self._scaler.transform(feature_vector.reshape(1, -1))
            probs = self._model.predict_proba(x)[0]
            return {BEHAVIOR_LABELS[i]: float(probs[i]) for i in range(len(BEHAVIOR_LABELS))}
        except Exception as exc:
            logger.debug("SVM classify error: %s", exc)
            return {}

    def train_from_directory(self, data_dir: str, save_path: Optional[str] = None):
        """Train SVM from labelled WAV files organized in subdirectories per class.
        Directory structure: data_dir/<behavior_label>/*.wav
        Returns training metrics dict.
        """
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score

        from agent.modules.audio_analyzer import AudioAnalyzer

        analyzer = AudioAnalyzer(use_wav2vec2=False)
        X, y = [], []
        data_path = Path(data_dir)
        for class_dir in data_path.iterdir():
            if class_dir.is_dir() and class_dir.name in BEHAVIOR_LABELS:
                label_idx = BEHAVIOR_LABELS.index(class_dir.name)
                for wav_file in class_dir.glob("*.wav"):
                    feat = analyzer.extract(str(wav_file))
                    if feat.is_valid:
                        X.append(analyzer.to_full_vector(feat))
                        y.append(label_idx)

        if len(X) < 10:
            logger.warning("Too few training samples (%d). Skipping SVM training.", len(X))
            return {"samples": len(X), "status": "insufficient_data"}

        X = np.array(X)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = SVC(kernel="rbf", probability=True, C=1.0, gamma="scale")

        # Cross-validation for quality assurance
        cv_scores = cross_val_score(model, X_scaled, y, cv=min(5, len(set(y))), scoring="accuracy")
        logger.info("SVM cross-validation accuracy: %.3f (+/- %.3f)", cv_scores.mean(), cv_scores.std() * 2)

        model.fit(X_scaled, y)

        save_path = save_path or str(self.MODEL_PATH)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler, "labels": BEHAVIOR_LABELS}, f)
        logger.info("SVM trained on %d samples, saved to %s", len(X), save_path)

        return {
            "samples": len(X),
            "cv_accuracy_mean": float(cv_scores.mean()),
            "cv_accuracy_std": float(cv_scores.std()),
            "status": "trained",
        }


class BehaviorClassifier:
    """
    Ensemble: SVM x 2.0 + Heuristic x 1.0 + VisualBoost x 0.5.
    Framework scoring: Gottman / Attachment / MRNI-R.
    Emotion text classification via distilroberta when transcript available.
    """

    def __init__(self):
        self._heuristic = HeuristicClassifier()
        self._svm = SVMClassifier()
        self._hf_manager = None

    def classify(
        self,
        audio,
        visual=None,
        text: Optional[str] = None,
    ) -> ClassificationResult:
        # --- Feature vector ---
        from agent.modules.audio_analyzer import AudioAnalyzer
        analyzer = AudioAnalyzer(use_wav2vec2=False)
        fv = analyzer.to_full_vector(audio)

        # --- Heuristic probabilities ---
        heur_probs = self._heuristic.classify(audio, visual, text)

        # --- SVM probabilities ---
        svm_probs = self._svm.classify(fv)

        # --- Emotion text classification (distilroberta) ---
        emotion_label, emotion_conf = self._classify_emotion_from_text(text)

        # --- Ensemble ---
        labels = BEHAVIOR_LABELS
        if svm_probs:
            raw = {l: heur_probs.get(l, 0.0) * 1.0 + svm_probs.get(l, 0.0) * 2.0 for l in labels}
        else:
            raw = {l: heur_probs.get(l, 0.0) for l in labels}

        # Boost from emotion text classification
        if emotion_label and emotion_label in EMOTION_TO_BEHAVIOR_WEIGHTS:
            emotion_weights = EMOTION_TO_BEHAVIOR_WEIGHTS[emotion_label]
            for behavior, weight in emotion_weights.items():
                if behavior in raw:
                    raw[behavior] += weight * emotion_conf

        # Visual boost
        if visual is not None and visual.available:
            raw["stonewalling"] += visual.suppression_score * 0.5 * raw.get("stonewalling", 0)
            raw["active_engagement"] += visual.eye_contact_score * 0.5 * raw.get("active_engagement", 0)
            if visual.microexpression_detected:
                micro_aus = visual.microexpression_aus or {}
                if micro_aus.get("AU1", 0) > 0.3:
                    raw["emotional_masking"] += 0.1
                if micro_aus.get("AU15", 0) > 0.3:
                    raw["emotional_openness"] += 0.05

        total = sum(raw.values()) or 1.0
        all_probs = {l: float(raw[l] / total) for l in labels}

        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        top_label, top_conf = sorted_probs[0]
        second_label, second_conf = sorted_probs[1] if len(sorted_probs) > 1 else ("uncertain", 0.0)

        if top_conf < 0.30:
            top_label = "uncertain"

        # --- Framework scoring ---
        framework = self._score_frameworks(all_probs, audio, visual)

        # --- Incongruence detection ---
        inc_score, inc_phrase = self._detect_incongruence(audio, text)

        # --- Safety gate ---
        distress_score = (
            all_probs.get("stonewalling", 0) * 0.4 +
            all_probs.get("emotional_masking", 0) * 0.3 +
            all_probs.get("withdrawal_avoidance", 0) * 0.2 +
            inc_score * 0.1
        )
        safety_triggered = distress_score > 0.80 or framework.gottman_risk > 0.75

        model_used = "svm+heuristic+emotion" if (svm_probs and emotion_label != "unknown") else \
                     "svm+heuristic" if svm_probs else "heuristic"

        return ClassificationResult(
            behavior_label=top_label,
            confidence=top_conf,
            secondary_label=second_label,
            secondary_confidence=second_conf,
            all_probabilities=all_probs,
            framework_scores=framework,
            incongruence_score=inc_score,
            incongruence_phrase=inc_phrase,
            safety_gate_triggered=safety_triggered,
            model_used=model_used,
            has_wav2vec2=audio.wav2vec2_embedding is not None,
            emotion_label=emotion_label,
            emotion_confidence=emotion_conf,
        )

    def _classify_emotion_from_text(self, text: Optional[str]) -> tuple:
        """Classify emotion from text transcript using distilroberta."""
        if not text or len(text.strip()) < 3:
            return "unknown", 0.0

        try:
            if self._hf_manager is None:
                import sys
                sys.path.insert(0, str(Path(__file__).parent.parent.parent))
                from tools.hf_model_manager import HFModelManager
                self._hf_manager = HFModelManager()
            label, confidence = self._hf_manager.extract_emotion_from_text(text)
            return label, confidence
        except Exception as exc:
            logger.debug("Emotion text classification failed: %s", exc)
            return "unknown", 0.0

    def _score_frameworks(self, probs: Dict[str, float], audio, visual) -> FrameworkScores:
        fs = FrameworkScores()

        # Gottman: stonewalling = primary male horseman
        fs.gottman_stonewalling = probs.get("stonewalling", 0.0)
        fs.gottman_defensiveness = probs.get("action_orientation", 0.0) * 0.5 + probs.get("emotional_masking", 0.0) * 0.3
        fs.gottman_contempt = 0.0
        if visual and visual.available:
            fs.gottman_contempt = max(visual.action_units.get("AU15", 0.0), visual.action_units.get("AU17", 0.0)) * 0.6
        fs.gottman_risk = min(1.0, (fs.gottman_stonewalling * 0.5 + fs.gottman_defensiveness * 0.3 + fs.gottman_contempt * 0.2))

        # Attachment theory
        avoidant_score = probs.get("withdrawal_avoidance", 0.0) * 0.4 + probs.get("stonewalling", 0.0) * 0.3 + probs.get("emotional_masking", 0.0) * 0.3
        secure_score = probs.get("active_engagement", 0.0) * 0.5 + probs.get("solution_offering", 0.0) * 0.3 + probs.get("emotional_openness", 0.0) * 0.2
        fs.attachment_avoidant = float(np.clip(avoidant_score, 0, 1))
        fs.attachment_secure = float(np.clip(secure_score, 0, 1))
        if fs.attachment_avoidant > 0.5:
            fs.attachment_style = "avoidant-dismissing"
        elif fs.attachment_secure > 0.5:
            fs.attachment_style = "secure"
        else:
            fs.attachment_style = "mixed"

        # MRNI-R Restrictive Emotionality proxy
        fs.mrni_restrictive_emotionality = (
            probs.get("stonewalling", 0.0) * 0.35 +
            probs.get("emotional_masking", 0.0) * 0.30 +
            probs.get("humor_deflection", 0.0) * 0.20 +
            (1.0 - probs.get("emotional_openness", 0.0)) * 0.15
        )

        # RLT Covert distress
        fs.rlt_covert_distress = (
            probs.get("withdrawal_avoidance", 0.0) * 0.4 +
            probs.get("stonewalling", 0.0) * 0.3 +
            audio.flat_affect_score * 0.3
        )

        return fs

    def _detect_incongruence(self, audio, text: Optional[str]) -> tuple:
        """Detect mismatch between words and prosodic/flat affect signals."""
        if text is None:
            return 0.0, ""

        text_lower = text.lower().strip()
        matched_phrase = ""
        for phrase in INCONGRUENCE_PHRASES:
            if phrase in text_lower:
                matched_phrase = phrase
                break

        if not matched_phrase:
            return 0.0, ""

        # Prosodic stress despite neutral phrase
        prosodic_mismatch = 0.0
        if audio.rms > 0.015 and audio.f0_mean > 0 and audio.flat_affect_score < 0.08:
            prosodic_mismatch = 0.6
        elif audio.pause_ratio > 0.55 and matched_phrase:
            prosodic_mismatch = 0.4

        inc_score = min(1.0, 0.4 + prosodic_mismatch)
        return float(inc_score), matched_phrase

    def get_behavior_description(self, label: str) -> str:
        return BEHAVIOR_DESCRIPTIONS.get(label, BEHAVIOR_DESCRIPTIONS["uncertain"])
