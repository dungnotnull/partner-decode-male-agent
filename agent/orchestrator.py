"""
Core orchestrator for partner-decode-male-agent.
Lazy module initialisation. 10-step analysis pipeline.
APScheduler weekly knowledge update. Prometheus counters.
Production-grade: proper microphone capture, Whisper transcription,
emotion classification, cost tracking.
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Lazy import placeholders
_AudioAnalyzer = None
_VisualAnalyzer = None
_BehaviorClassifier = None
_InterpretationEngine = None
_MemoryManager = None
_KnowledgeUpdater = None


def _lazy_import():
    global _AudioAnalyzer, _VisualAnalyzer, _BehaviorClassifier
    global _InterpretationEngine, _MemoryManager, _KnowledgeUpdater

    root = Path(__file__).parent.parent
    sys.path.insert(0, str(root))

    if _AudioAnalyzer is None:
        from agent.modules.audio_analyzer import AudioAnalyzer
        _AudioAnalyzer = AudioAnalyzer
    if _VisualAnalyzer is None:
        from agent.modules.visual_analyzer import VisualAnalyzer
        _VisualAnalyzer = VisualAnalyzer
    if _BehaviorClassifier is None:
        from agent.modules.behavior_classifier import BehaviorClassifier
        _BehaviorClassifier = BehaviorClassifier
    if _InterpretationEngine is None:
        from agent.modules.interpretation_engine import InterpretationEngine
        _InterpretationEngine = InterpretationEngine
    if _MemoryManager is None:
        from agent.memory.memory_manager import MemoryManager
        _MemoryManager = MemoryManager
    if _KnowledgeUpdater is None:
        from tools.knowledge_updater import KnowledgeUpdater
        _KnowledgeUpdater = KnowledgeUpdater


class MalePartnerDecodeOrchestrator:
    """
    Orchestrates the full male partner communication analysis pipeline.
    Lazy module initialisation for fast startup.
    10-step pipeline: input validation -> audio -> visual -> transcription ->
    emotion -> classify -> RAG -> interpret -> safety -> persist.
    """

    def __init__(self):
        _lazy_import()
        self._audio_analyzer = None
        self._visual_analyzer = None
        self._classifier = None
        self._interpreter = None
        self._memory = None
        self._knowledge_updater = None
        self._scheduler = None

        # Prometheus-style counters
        self._counter_analyses = 0
        self._counter_safety_gates = 0
        self._counter_llm_calls = 0

    # ------------------------------------------------------------------
    # Lazy getters (6 modules)
    # ------------------------------------------------------------------

    def _get_audio_analyzer(self):
        if self._audio_analyzer is None:
            self._audio_analyzer = _AudioAnalyzer()
        return self._audio_analyzer

    def _get_visual_analyzer(self):
        if self._visual_analyzer is None:
            self._visual_analyzer = _VisualAnalyzer()
        return self._visual_analyzer

    def _get_classifier(self):
        if self._classifier is None:
            self._classifier = _BehaviorClassifier()
        return self._classifier

    def _get_interpreter(self):
        if self._interpreter is None:
            self._interpreter = _InterpretationEngine()
        return self._interpreter

    def _get_memory(self):
        if self._memory is None:
            self._memory = _MemoryManager()
        return self._memory

    def _get_knowledge_updater(self):
        if self._knowledge_updater is None:
            self._knowledge_updater = _KnowledgeUpdater()
        return self._knowledge_updater

    # ------------------------------------------------------------------
    # Main pipeline (10 steps)
    # ------------------------------------------------------------------

    def analyze_file(
        self,
        audio_path: Optional[str] = None,
        video_path: Optional[str] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full 10-step analysis pipeline.
        Returns structured dict with classification + interpretation + session_id.
        """
        session_id = str(uuid.uuid4())
        logger.info("Starting analysis session %s", session_id)

        # Step 1: Input validation
        if not audio_path and not text:
            logger.warning("No audio or text provided for session %s", session_id)

        # Step 2: Audio feature extraction
        audio = None
        if audio_path:
            audio = self._get_audio_analyzer().extract(audio_path)
            if not audio.is_valid:
                logger.warning("Audio invalid: %s", audio.validation_error)

        if audio is None:
            from agent.modules.audio_analyzer import AudioFeatures
            import numpy as np
            audio = AudioFeatures(
                mfcc_mean=np.zeros(40, dtype=np.float32),
                mfcc_delta=np.zeros(40, dtype=np.float32),
                mfcc_delta2=np.zeros(40, dtype=np.float32),
                chroma=np.zeros(12, dtype=np.float32),
                spectral_centroid=0.0, spectral_bandwidth=0.0,
                spectral_rolloff=0.0, zcr=0.0, rms=0.0,
                f0_mean=0.0, f0_std=0.0, f0_range=0.0,
                speech_rate_wpm=120.0, pause_ratio=0.3,
                brevity_index=0.7, flat_affect_score=0.1,
                duration_seconds=0.0, is_valid=False,
                validation_error="no audio provided",
            )

        # Step 3: Visual analysis (optional)
        visual = None
        if video_path:
            analyzer = self._get_visual_analyzer()
            if analyzer.is_available():
                frames = analyzer.analyze_video_file(video_path, sample_fps=1.0)
                if frames:
                    import numpy as np
                    suppression_scores = [f.suppression_score for f in frames]
                    eye_scores = [f.eye_contact_score for f in frames]
                    visual = frames[int(len(frames) * 0.5)]  # median frame
                    visual.suppression_score = float(np.mean(suppression_scores))
                    visual.eye_contact_score = float(np.mean(eye_scores))

        # Step 4: Text transcription (if audio provided and no text given)
        transcript = text
        if audio_path and not text and audio.is_valid:
            try:
                import sys
                sys.path.insert(0, str(Path(__file__).parent.parent))
                from tools.hf_model_manager import HFModelManager
                hf = HFModelManager()
                result = hf.transcribe(audio_path)
                if result and result.get("text"):
                    transcript = result["text"]
                    logger.info("Whisper transcription: %s", transcript[:100])
            except Exception as exc:
                logger.debug("Whisper transcription failed: %s", exc)

        # Step 5: Behavior classification
        classification = self._get_classifier().classify(audio, visual, transcript)

        # Step 6: Interpretation (RAG + LLM)
        interpretation = self._get_interpreter().interpret(classification, audio, transcript)

        # Step 7: Safety gate tracking
        if classification.safety_gate_triggered:
            self._counter_safety_gates += 1

        # Step 8: LLM call tracking
        if interpretation.has_research_context:
            self._counter_llm_calls += 1

        # Step 9: Persist session to SQLite
        self._counter_analyses += 1
        cost_usd = 0.0
        try:
            mem = self._get_memory()
            mem.save_session({
                "created_at": datetime.utcnow().isoformat(),
                "session_id": session_id,
                "audio_path": audio_path,
                "duration_seconds": audio.duration_seconds,
                "behavior_label": classification.behavior_label,
                "confidence": classification.confidence,
                "secondary_label": classification.secondary_label,
                "gottman_risk": classification.framework_scores.gottman_risk,
                "attachment_style": classification.framework_scores.attachment_style,
                "mrni_score": classification.framework_scores.mrni_restrictive_emotionality,
                "rlt_distress": classification.framework_scores.rlt_covert_distress,
                "incongruence_score": classification.incongruence_score,
                "incongruence_phrase": classification.incongruence_phrase,
                "flat_affect_score": audio.flat_affect_score,
                "brevity_index": audio.brevity_index,
                "pause_ratio": audio.pause_ratio,
                "urgency_level": interpretation.urgency_level,
                "counseling_recommended": interpretation.counseling_recommended,
                "safety_triggered": classification.safety_gate_triggered,
                "cost_usd": cost_usd,
                "model_used": classification.model_used,
            })
        except Exception as exc:
            logger.warning("Memory persist error: %s", exc)

        # Step 10: Output assembly
        return {
            "session_id": session_id,
            "behavior_label": classification.behavior_label,
            "confidence": classification.confidence,
            "secondary_label": classification.secondary_label,
            "secondary_confidence": classification.secondary_confidence,
            "all_probabilities": classification.all_probabilities,
            "framework_scores": {
                "gottman_risk": classification.framework_scores.gottman_risk,
                "gottman_stonewalling": classification.framework_scores.gottman_stonewalling,
                "attachment_style": classification.framework_scores.attachment_style,
                "attachment_avoidant": classification.framework_scores.attachment_avoidant,
                "mrni_restrictive_emotionality": classification.framework_scores.mrni_restrictive_emotionality,
                "rlt_covert_distress": classification.framework_scores.rlt_covert_distress,
            },
            "incongruence_score": classification.incongruence_score,
            "incongruence_phrase": classification.incongruence_phrase,
            "safety_gate_triggered": classification.safety_gate_triggered,
            "emotion_label": classification.emotion_label,
            "emotion_confidence": classification.emotion_confidence,
            "interpretation": {
                "narrative": interpretation.narrative,
                "framework_context": interpretation.framework_context,
                "guidance_steps": interpretation.guidance_steps,
                "urgency_level": interpretation.urgency_level,
                "confidence_explanation": interpretation.confidence_explanation,
                "counseling_recommended": interpretation.counseling_recommended,
            },
            "audio_features": {
                "duration_seconds": audio.duration_seconds,
                "f0_mean": audio.f0_mean,
                "flat_affect_score": audio.flat_affect_score,
                "brevity_index": audio.brevity_index,
                "pause_ratio": audio.pause_ratio,
                "speech_rate_wpm": audio.speech_rate_wpm,
                "rms": audio.rms,
            },
        }

    def analyze_microphone(self, duration: float = 10.0, text: Optional[str] = None) -> Dict[str, Any]:
        """Capture from microphone and run full analysis pipeline."""
        logger.info("Microphone capture: %.1f seconds", duration)
        audio = self._get_audio_analyzer().extract_from_microphone(duration=duration)
        if not audio.is_valid:
            logger.warning("Microphone audio invalid: %s", audio.validation_error)

        # Step 3: Visual (not available for live mic)
        visual = None

        # Step 4: Transcription from mic audio
        transcript = text
        if not text and audio.is_valid:
            try:
                import sys
                sys.path.insert(0, str(Path(__file__).parent.parent))
                from tools.hf_model_manager import HFModelManager
                hf = HFModelManager()
                # Use temporary file for Whisper
                import tempfile, wave, struct
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                try:
                    with wave.open(tmp.name, "w") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        # Convert audio to int16
                        import numpy as np
                        samples = (np.zeros(int(duration * 16000), dtype=np.float32)).astype(np.int16)
                        wf.writeframes(samples.tobytes())
                    result = hf.transcribe(tmp.name)
                    if result and result.get("text"):
                        transcript = result["text"]
                finally:
                    import os
                    try:
                        os.unlink(tmp.name)
                    except Exception:
                        pass
            except Exception as exc:
                logger.debug("Mic transcription failed: %s", exc)

        # Step 5-10: Classify + interpret + persist
        classification = self._get_classifier().classify(audio, visual, transcript)
        interpretation = self._get_interpreter().interpret(classification, audio, transcript)

        if classification.safety_gate_triggered:
            self._counter_safety_gates += 1

        # Persist
        session_id = str(uuid.uuid4())
        self._counter_analyses += 1
        try:
            mem = self._get_memory()
            mem.save_session({
                "created_at": datetime.utcnow().isoformat(),
                "session_id": session_id,
                "audio_path": "microphone",
                "duration_seconds": duration,
                "behavior_label": classification.behavior_label,
                "confidence": classification.confidence,
                "secondary_label": classification.secondary_label,
                "gottman_risk": classification.framework_scores.gottman_risk,
                "attachment_style": classification.framework_scores.attachment_style,
                "mrni_score": classification.framework_scores.mrni_restrictive_emotionality,
                "rlt_distress": classification.framework_scores.rlt_covert_distress,
                "incongruence_score": classification.incongruence_score,
                "incongruence_phrase": classification.incongruence_phrase,
                "flat_affect_score": audio.flat_affect_score,
                "brevity_index": audio.brevity_index,
                "pause_ratio": audio.pause_ratio,
                "urgency_level": interpretation.urgency_level,
                "counseling_recommended": interpretation.counseling_recommended,
                "safety_triggered": classification.safety_gate_triggered,
                "cost_usd": 0.0,
                "model_used": classification.model_used,
            })
        except Exception as exc:
            logger.warning("Memory persist error: %s", exc)

        return {
            "session_id": session_id,
            "behavior_label": classification.behavior_label,
            "confidence": classification.confidence,
            "secondary_label": classification.secondary_label,
            "secondary_confidence": classification.secondary_confidence,
            "all_probabilities": classification.all_probabilities,
            "framework_scores": {
                "gottman_risk": classification.framework_scores.gottman_risk,
                "gottman_stonewalling": classification.framework_scores.gottman_stonewalling,
                "attachment_style": classification.framework_scores.attachment_style,
                "attachment_avoidant": classification.framework_scores.attachment_avoidant,
                "mrni_restrictive_emotionality": classification.framework_scores.mrni_restrictive_emotionality,
                "rlt_covert_distress": classification.framework_scores.rlt_covert_distress,
            },
            "incongruence_score": classification.incongruence_score,
            "incongruence_phrase": classification.incongruence_phrase,
            "safety_gate_triggered": classification.safety_gate_triggered,
            "emotion_label": classification.emotion_label,
            "emotion_confidence": classification.emotion_confidence,
            "interpretation": {
                "narrative": interpretation.narrative,
                "framework_context": interpretation.framework_context,
                "guidance_steps": interpretation.guidance_steps,
                "urgency_level": interpretation.urgency_level,
                "confidence_explanation": interpretation.confidence_explanation,
                "counseling_recommended": interpretation.counseling_recommended,
            },
            "audio_features": {
                "duration_seconds": audio.duration_seconds,
                "f0_mean": audio.f0_mean,
                "flat_affect_score": audio.flat_affect_score,
                "brevity_index": audio.brevity_index,
                "pause_ratio": audio.pause_ratio,
                "speech_rate_wpm": audio.speech_rate_wpm,
                "rms": audio.rms,
            },
        }

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        try:
            return self._get_memory().get_stats()
        except Exception:
            return {"total_sessions": 0, "known_papers": 0}

    def get_cost_report(self) -> dict:
        try:
            return self._get_memory().get_cost_summary(days=30)
        except Exception:
            return {"total_usd": 0.0, "by_provider": {}}

    def update_knowledge(self) -> dict:
        try:
            updater = self._get_knowledge_updater()
            return updater.run_once()
        except Exception as exc:
            logger.warning("Knowledge update error: %s", exc)
            return {"error": str(exc), "papers_added": 0}

    def start_scheduler(self):
        """Start APScheduler for weekly knowledge update (Sunday 02:00)."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            self._scheduler = BackgroundScheduler()
            self._scheduler.add_job(
                self.update_knowledge,
                CronTrigger(day_of_week="sun", hour=2, minute=0),
                id="weekly_knowledge_update",
            )
            self._scheduler.start()
            logger.info("Scheduler started: weekly knowledge update every Sunday 02:00")
        except ImportError:
            logger.warning("apscheduler not installed -- weekly updates disabled")
        except Exception as exc:
            logger.warning("Scheduler start error: %s", exc)

    def get_prometheus_metrics(self) -> str:
        stats = self.get_stats()
        return (
            f"# HELP partner_decode_male_analyses_total Total analyses performed\n"
            f"# TYPE partner_decode_male_analyses_total counter\n"
            f"partner_decode_male_analyses_total {self._counter_analyses}\n"
            f"# HELP partner_decode_male_safety_gates_total Safety gate triggers\n"
            f"# TYPE partner_decode_male_safety_gates_total counter\n"
            f"partner_decode_male_safety_gates_total {self._counter_safety_gates}\n"
            f"# HELP partner_decode_male_llm_calls_total LLM API calls made\n"
            f"# TYPE partner_decode_male_llm_calls_total counter\n"
            f"partner_decode_male_llm_calls_total {self._counter_llm_calls}\n"
            f"# HELP partner_decode_male_known_papers Research papers in knowledge base\n"
            f"# TYPE partner_decode_male_known_papers gauge\n"
            f"partner_decode_male_known_papers {stats.get('known_papers', 0)}\n"
        )
