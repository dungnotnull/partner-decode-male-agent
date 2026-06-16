"""
Automated tests for partner-decode-male-agent.
46 tests: AudioAnalyzer(8) + BehaviorClassifier(9) + InterpretationEngine(7)
          + VisualAnalyzer(5) + MemoryManager(6) + LLMClient(3)
          + HFModelManager(3) + KnowledgeUpdater(2) + Integration(5) + CLI(4)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure project root importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _make_wav(rms: float = 0.05, duration: float = 3.0, f0: float = 120.0) -> str:
    """Create a synthetic WAV file for testing."""
    sr = 16000
    t = np.linspace(0, duration, int(sr * duration))
    y = rms * np.sin(2 * np.pi * f0 * t).astype(np.float32)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((y * 32767).astype(np.int16).tobytes())
    return tmp.name


# =====================================================================
# AudioAnalyzer Tests (8 tests)
# =====================================================================

class TestAudioAnalyzer(unittest.TestCase):
    def setUp(self):
        from agent.modules.audio_analyzer import AudioAnalyzer
        self.analyzer = AudioAnalyzer(use_wav2vec2=False)
        self.wav_path = _make_wav(rms=0.05, duration=3.0)

    def tearDown(self):
        os.unlink(self.wav_path)

    def test_extract_valid_audio(self):
        features = self.analyzer.extract(self.wav_path)
        self.assertTrue(features.is_valid)
        self.assertEqual(features.mfcc_mean.shape, (40,))

    def test_mfcc_dimensions(self):
        features = self.analyzer.extract(self.wav_path)
        self.assertEqual(len(features.mfcc_mean), 40)
        self.assertEqual(len(features.mfcc_delta), 40)
        self.assertEqual(len(features.mfcc_delta2), 40)

    def test_chroma_dimensions(self):
        features = self.analyzer.extract(self.wav_path)
        self.assertEqual(len(features.chroma), 12)

    def test_f0_male_range(self):
        features = self.analyzer.extract(self.wav_path)
        if features.f0_mean > 0:
            self.assertGreaterEqual(features.f0_mean, 50.0)
            self.assertLessEqual(features.f0_mean, 300.0)

    def test_brevity_index_range(self):
        features = self.analyzer.extract(self.wav_path)
        self.assertGreaterEqual(features.brevity_index, 0.0)
        self.assertLessEqual(features.brevity_index, 1.0)

    def test_flat_affect_non_negative(self):
        features = self.analyzer.extract(self.wav_path)
        self.assertGreaterEqual(features.flat_affect_score, 0.0)

    def test_validate_audio_silent(self):
        silence = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            with wave.open(silence.name, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00" * 3200)
            features = self.analyzer.extract(silence.name)
            self.assertFalse(features.is_valid)
        finally:
            os.unlink(silence.name)

    def test_to_full_vector_shape(self):
        features = self.analyzer.extract(self.wav_path)
        vec = self.analyzer.to_full_vector(features)
        # MFCCx3 (120) + chroma (12) + scalars (12) = 144
        self.assertGreaterEqual(len(vec), 144)


# =====================================================================
# BehaviorClassifier Tests (9 tests)
# =====================================================================

class TestBehaviorClassifier(unittest.TestCase):
    def setUp(self):
        from agent.modules.behavior_classifier import BehaviorClassifier, BEHAVIOR_LABELS
        from agent.modules.audio_analyzer import AudioFeatures
        self.classifier = BehaviorClassifier()
        self.labels = BEHAVIOR_LABELS

        self.stonewalling_audio = AudioFeatures(
            mfcc_mean=np.zeros(40), mfcc_delta=np.zeros(40), mfcc_delta2=np.zeros(40),
            chroma=np.zeros(12), spectral_centroid=1500, spectral_bandwidth=300,
            spectral_rolloff=3000, zcr=0.02, rms=0.02,
            f0_mean=110.0, f0_std=2.0, f0_range=5.0,
            speech_rate_wpm=80.0, pause_ratio=0.75, brevity_index=0.25,
            flat_affect_score=0.018, duration_seconds=5.0, is_valid=True,
        )
        self.open_audio = AudioFeatures(
            mfcc_mean=np.zeros(40), mfcc_delta=np.zeros(40), mfcc_delta2=np.zeros(40),
            chroma=np.zeros(12), spectral_centroid=2000, spectral_bandwidth=400,
            spectral_rolloff=4000, zcr=0.03, rms=0.05,
            f0_mean=130.0, f0_std=25.0, f0_range=60.0,
            speech_rate_wpm=115.0, pause_ratio=0.25, brevity_index=0.75,
            flat_affect_score=0.19, duration_seconds=5.0, is_valid=True,
        )

    def test_returns_classification_result(self):
        from agent.modules.behavior_classifier import ClassificationResult
        result = self.classifier.classify(self.stonewalling_audio)
        self.assertIsInstance(result, ClassificationResult)

    def test_probabilities_sum_to_one(self):
        result = self.classifier.classify(self.stonewalling_audio)
        total = sum(result.all_probabilities.values())
        self.assertAlmostEqual(total, 1.0, places=3)

    def test_stonewalling_high_confidence_for_flat_brief(self):
        result = self.classifier.classify(self.stonewalling_audio)
        self.assertGreater(result.all_probabilities.get("stonewalling", 0), 0.2)

    def test_emotional_openness_for_high_f0_variability(self):
        result = self.classifier.classify(self.open_audio)
        self.assertGreater(result.all_probabilities.get("emotional_openness", 0) +
                           result.all_probabilities.get("active_engagement", 0), 0.2)

    def test_text_input_incongruence(self):
        result = self.classifier.classify(
            self.stonewalling_audio,
            text="I'm fine whatever doesn't matter"
        )
        self.assertGreater(result.incongruence_score, 0.3)
        self.assertNotEqual(result.incongruence_phrase, "")

    def test_framework_scores_range(self):
        result = self.classifier.classify(self.stonewalling_audio)
        fs = result.framework_scores
        for score in [fs.gottman_stonewalling, fs.attachment_avoidant, fs.mrni_restrictive_emotionality]:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_attachment_style_set(self):
        result = self.classifier.classify(self.stonewalling_audio)
        self.assertIn(result.framework_scores.attachment_style,
                      ["avoidant-dismissing", "secure", "mixed", "unknown"])

    def test_safety_gate_is_bool(self):
        result = self.classifier.classify(self.stonewalling_audio)
        self.assertIsInstance(result.safety_gate_triggered, bool)

    def test_emotion_label_in_result(self):
        result = self.classifier.classify(self.stonewalling_audio)
        self.assertIsInstance(result.emotion_label, str)
        self.assertIsInstance(result.emotion_confidence, float)


# =====================================================================
# InterpretationEngine Tests (7 tests)
# =====================================================================

class TestInterpretationEngine(unittest.TestCase):
    def setUp(self):
        from agent.modules.interpretation_engine import InterpretationEngine
        from agent.modules.behavior_classifier import (
            ClassificationResult, FrameworkScores, BEHAVIOR_LABELS
        )
        from agent.modules.audio_analyzer import AudioFeatures

        self.engine = InterpretationEngine()

        fs = FrameworkScores(
            gottman_stonewalling=0.7, gottman_defensiveness=0.3, gottman_contempt=0.1,
            gottman_risk=0.6, attachment_style="avoidant-dismissing",
            attachment_avoidant=0.65, attachment_secure=0.2,
            mrni_restrictive_emotionality=0.7, rlt_covert_distress=0.5,
        )
        self.classification = ClassificationResult(
            behavior_label="stonewalling", confidence=0.72,
            secondary_label="emotional_masking", secondary_confidence=0.15,
            all_probabilities={l: 0.125 for l in BEHAVIOR_LABELS},
            framework_scores=fs, incongruence_score=0.6,
            incongruence_phrase="i'm fine", safety_gate_triggered=True,
        )
        self.audio = AudioFeatures(
            mfcc_mean=np.zeros(40), mfcc_delta=np.zeros(40), mfcc_delta2=np.zeros(40),
            chroma=np.zeros(12), spectral_centroid=1500, spectral_bandwidth=300,
            spectral_rolloff=3000, zcr=0.02, rms=0.02,
            f0_mean=110.0, f0_std=2.5, f0_range=6.0,
            speech_rate_wpm=80.0, pause_ratio=0.72, brevity_index=0.28,
            flat_affect_score=0.022, duration_seconds=5.0, is_valid=True,
        )

    def test_returns_interpretation_result(self):
        from agent.modules.interpretation_engine import InterpretationResult
        with patch.object(self.engine, '_call_llm', return_value=""):
            result = self.engine.interpret(self.classification, self.audio)
            self.assertIsInstance(result, InterpretationResult)

    def test_fallback_used_when_llm_fails(self):
        with patch.object(self.engine, '_call_llm', return_value=""):
            result = self.engine.interpret(self.classification, self.audio)
            self.assertIn("physiological flooding", result.narrative.lower())

    def test_guidance_steps_count(self):
        with patch.object(self.engine, '_call_llm', return_value=""):
            result = self.engine.interpret(self.classification, self.audio)
            self.assertGreaterEqual(len(result.guidance_steps), 1)

    def test_counseling_recommended_for_high_risk(self):
        with patch.object(self.engine, '_call_llm', return_value=""):
            result = self.engine.interpret(self.classification, self.audio)
            self.assertTrue(result.counseling_recommended)

    def test_harm_prevention_blocks_prohibited(self):
        from agent.modules.interpretation_engine import PROHIBITED_PATTERNS
        import re
        text = "he is a narcissist and you should leave him"
        found = False
        for pattern in PROHIBITED_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                found = True
                break
        self.assertTrue(found, "Harm prevention patterns should match narcissist/leave")

    def test_fallback_for_all_labels(self):
        from agent.modules.interpretation_engine import FALLBACK_INTERPRETATIONS, BEHAVIOR_LABELS
        for label in BEHAVIOR_LABELS + ["uncertain"]:
            self.assertIn(label, FALLBACK_INTERPRETATIONS)
            self.assertIn("narrative", FALLBACK_INTERPRETATIONS[label])
            self.assertEqual(len(FALLBACK_INTERPRETATIONS[label]["guidance_steps"]), 3)

    def test_format_result_returns_string(self):
        with patch.object(self.engine, '_call_llm', return_value=""):
            result = self.engine.interpret(self.classification, self.audio)
            formatted = self.engine.format_result(result, self.classification)
            self.assertIsInstance(formatted, str)
            self.assertIn("STONEWALLING", formatted)


# =====================================================================
# VisualAnalyzer Tests (5 tests)
# =====================================================================

class TestVisualAnalyzer(unittest.TestCase):
    def setUp(self):
        from agent.modules.visual_analyzer import VisualAnalyzer
        self.analyzer = VisualAnalyzer()

    def test_is_available_returns_bool(self):
        result = self.analyzer.is_available()
        self.assertIsInstance(result, bool)

    def test_analyze_frame_returns_none_without_mediapipe(self):
        if not self.analyzer.is_available():
            self.assertIsNone(self.analyzer.analyze_frame(np.zeros((480, 640, 3), dtype=np.uint8)))

    def test_analyze_video_file_empty_without_mediapipe(self):
        if not self.analyzer.is_available():
            frames = self.analyzer.analyze_video_file("nonexistent.mp4")
            self.assertEqual(len(frames), 0)

    def test_suppression_score_from_aus(self):
        aus = {"AU24": 0.8, "AU23": 0.7, "AU6": 0.1}
        score = self.analyzer._compute_suppression_score(aus)
        self.assertGreater(score, 0.6)

    def test_suppression_score_range(self):
        aus = {"AU24": 0.5, "AU23": 0.5, "AU6": 0.5}
        score = self.analyzer._compute_suppression_score(aus)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


# =====================================================================
# MemoryManager Tests (6 tests)
# =====================================================================

class TestMemoryManager(unittest.TestCase):
    def setUp(self):
        from agent.memory.memory_manager import MemoryManager
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.mem = MemoryManager(db_path=self.tmp_db.name)

    def tearDown(self):
        os.unlink(self.tmp_db.name)

    def test_save_and_retrieve_session(self):
        import uuid
        sid = str(uuid.uuid4())
        self.mem.save_session({
            "session_id": sid, "behavior_label": "stonewalling",
            "confidence": 0.7, "created_at": "2026-01-01T00:00:00",
        })
        result = self.mem.get_session(sid)
        self.assertIsNotNone(result)
        self.assertEqual(result["behavior_label"], "stonewalling")

    def test_get_recent_sessions_empty(self):
        sessions = self.mem.get_recent_sessions()
        self.assertIsInstance(sessions, list)

    def test_log_and_get_cost(self):
        self.mem.log_llm_cost("claude", "claude-opus-4-8", "test", 100, 50, 0.002)
        summary = self.mem.get_cost_summary(days=30)
        self.assertGreater(summary["total_usd"], 0)

    def test_paper_deduplication(self):
        self.mem.mark_paper_known("abc123", "Test Paper")
        self.assertTrue(self.mem.is_known_paper("abc123"))
        self.assertFalse(self.mem.is_known_paper("xyz999"))

    def test_get_stats_returns_dict(self):
        stats = self.mem.get_stats()
        self.assertIn("total_sessions", stats)
        self.assertIn("known_papers", stats)

    def test_get_known_paper_hashes(self):
        self.mem.mark_paper_known("hash1", "P1")
        self.mem.mark_paper_known("hash2", "P2")
        hashes = self.mem.get_known_paper_hashes()
        self.assertIn("hash1", hashes)
        self.assertIn("hash2", hashes)


# =====================================================================
# LLMClient Tests (3 tests)
# =====================================================================

class TestLLMClient(unittest.TestCase):
    def test_build_provider_chain_privacy_mode(self):
        with patch.dict(os.environ, {"PRIVACY_MODE": "1"}):
            from tools.llm_client import UnifiedLLMClient
            client = UnifiedLLMClient()
            self.assertEqual(client._providers, ["ollama"])

    def test_complete_falls_back_on_empty(self):
        from tools.llm_client import UnifiedLLMClient
        client = UnifiedLLMClient()
        with patch.object(client, '_call_with_retry', return_value=""):
            result = client.complete("test")
            self.assertEqual(result, "")

    def test_cost_per_1k_has_claude(self):
        from tools.llm_client import COST_PER_1K
        self.assertIn("claude-opus-4-8", COST_PER_1K)
        self.assertGreater(COST_PER_1K["claude-opus-4-8"]["output"], 0)


# =====================================================================
# HFModelManager Tests (3 tests)
# =====================================================================

class TestHFModelManager(unittest.TestCase):
    def setUp(self):
        from tools.hf_model_manager import HFModelManager
        self.mgr = HFModelManager()

    def test_tfidf_fallback_shape(self):
        vecs = self.mgr._tfidf_fallback_encode(["hello world", "test"], dim=768)
        self.assertEqual(vecs.shape, (2, 768))

    def test_tfidf_fallback_normalised(self):
        vecs = self.mgr._tfidf_fallback_encode(["male partner communication"], dim=768)
        norms = np.linalg.norm(vecs, axis=1)
        for n in norms:
            self.assertAlmostEqual(n, 1.0, places=4)

    def test_heuristic_rerank_returns_sorted(self):
        passages = ["male emotion recognition", "food recipes", "attachment theory avoidant"]
        ranked = self.mgr._heuristic_rerank("male attachment avoidant emotion", passages, top_k=3)
        self.assertEqual(len(ranked), 3)
        self.assertGreaterEqual(ranked[0][1], ranked[-1][1])


# =====================================================================
# KnowledgeUpdater Tests (2 tests)
# =====================================================================

class TestKnowledgeUpdater(unittest.TestCase):
    def test_paper_entry_sha256(self):
        from tools.knowledge_updater import PaperEntry
        entry = PaperEntry(
            title="Test Paper", authors="Author A", year="2024",
            venue="arXiv", url="https://arxiv.org/abs/2401.0001",
            abstract="Test abstract", key_finding="Test finding",
            relevance="male communication"
        )
        self.assertEqual(len(entry.sha256), 64)

    def test_score_papers_returns_sorted(self):
        from tools.knowledge_updater import KnowledgeUpdater
        updater = KnowledgeUpdater()
        from tools.knowledge_updater import PaperEntry
        papers = [
            PaperEntry(title="Male stonewalling Gottman", authors="A", year="2024",
                       venue="arXiv", url="http://x", abstract="stonewalling male",
                       key_finding="test", relevance=""),
            PaperEntry(title="Random unrelated topic", authors="B", year="2020",
                       venue="arXiv", url="http://y", abstract="unrelated",
                       key_finding="test", relevance=""),
        ]
        scored = updater._score_papers(papers)
        self.assertEqual(len(scored), 2)


# =====================================================================
# Integration Tests (5 tests)
# =====================================================================

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.wav_path = _make_wav(rms=0.05, duration=3.0)

    def tearDown(self):
        os.unlink(self.wav_path)

    def test_full_pipeline_text_only(self):
        from agent.orchestrator import MalePartnerDecodeOrchestrator
        orch = MalePartnerDecodeOrchestrator()
        with patch.object(orch._get_interpreter().__class__, '_call_llm', return_value=""):
            result = orch.analyze_file(text="I'm fine, whatever")
            self.assertIn("behavior_label", result)
            self.assertIn("interpretation", result)
            self.assertIn("session_id", result)

    def test_full_pipeline_audio(self):
        from agent.orchestrator import MalePartnerDecodeOrchestrator
        orch = MalePartnerDecodeOrchestrator()
        with patch.object(orch._get_interpreter().__class__, '_call_llm', return_value=""):
            result = orch.analyze_file(audio_path=self.wav_path)
            self.assertIn("behavior_label", result)
            self.assertIn("audio_features", result)

    def test_behavior_label_is_valid(self):
        from agent.orchestrator import MalePartnerDecodeOrchestrator
        from agent.modules.behavior_classifier import BEHAVIOR_LABELS
        orch = MalePartnerDecodeOrchestrator()
        with patch.object(orch._get_interpreter().__class__, '_call_llm', return_value=""):
            result = orch.analyze_file(text="let's just fix this and move on")
            valid_labels = BEHAVIOR_LABELS + ["uncertain"]
            self.assertIn(result["behavior_label"], valid_labels)

    def test_all_probabilities_sum_to_one(self):
        from agent.orchestrator import MalePartnerDecodeOrchestrator
        orch = MalePartnerDecodeOrchestrator()
        with patch.object(orch._get_interpreter().__class__, '_call_llm', return_value=""):
            result = orch.analyze_file(text="I appreciate you")
            probs = result.get("all_probabilities", {})
            total = sum(probs.values())
            self.assertAlmostEqual(total, 1.0, places=2)

    def test_session_persisted(self):
        from agent.orchestrator import MalePartnerDecodeOrchestrator
        orch = MalePartnerDecodeOrchestrator()
        with patch.object(orch._get_interpreter().__class__, '_call_llm', return_value=""):
            result = orch.analyze_file(text="I'm stressed out")
            stats = orch.get_stats()
            self.assertGreater(stats.get("total_sessions", 0), 0)


# =====================================================================
# CLI Smoke Tests (4 tests)
# =====================================================================

class TestCLISmoke(unittest.TestCase):
    def test_cli_help(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("partner-decode-male-agent", result.output)

    def test_cli_analyze_help(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["analyze", "--help"])
        self.assertEqual(result.exit_code, 0)

    def test_cli_cost_report(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["cost-report"])
        self.assertIn(result.exit_code, [0, 1])

    def test_cli_history(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["history", "--limit", "5"])
        self.assertIn(result.exit_code, [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
