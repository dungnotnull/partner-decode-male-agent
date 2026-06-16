# CLAUDE.md — partner-decode-male-agent

## Agent Identity

**Name:** partner-decode-male-agent
**Tagline:** Multimodal AI that decodes male partner communication patterns, emotional states, and behavioral intent — helping partners understand each other with empathy and science.
**Current Build Phase:** Phase 0 — Architecture Defined (Ready for Implementation)
**Cluster:** G — Multimodal Behavior & Emotion AI Agents

---

## Problem Statement

Male communication is often characterised by brevity, emotional masking (stoicism), action-orientation, and non-verbal signals that are easily misread by partners. Research shows that 80% of Gottman's "stonewallers" are male, and covert depression in men frequently manifests as withdrawal or irritability rather than sadness. Partners frequently interpret these patterns as indifference, rejection, or emotional unavailability — creating cycles of conflict and disconnection.

This agent autonomously captures voice audio, optional text, and optional video frames from a male partner interaction, extracts multimodal prosodic and visual features, classifies communication patterns against validated psychological frameworks (Gottman Four Horsemen, Attachment Theory, Masculine Norms Inventory, Relational Life Therapy), and delivers empathic, science-based interpretations to the partner. Safety gates ensure the tool is used for mutual understanding only and recommends professional couples counseling when high-conflict or clinical patterns are detected.

---

## Agent Architecture Summary

```
Audio/Text/Video Input
        ↓
1. AudioAnalyzer     — MFCC 40 + Δ + ΔΔ + chroma + spectral + F0 (85–180 Hz male range)
                       + wav2vec2-base 768-dim embedding + speech_rate + pause_ratio
                       + brevity_index + flat_affect_score
        ↓
2. VisualAnalyzer    — MediaPipe FaceMesh 468 landmarks
                       + Action Units (AU) for stoicism/suppression detection
                       + eye-contact proxy + microexpression detection (<200ms)
        ↓
3. BehaviorClassifier — 8 male communication classes:
                        stonewalling / emotional_masking / humor_deflection /
                        action_orientation / withdrawal_avoidance /
                        active_engagement / solution_offering / emotional_openness
                        + Gottman / Attachment / Masculine Norms framework scoring
                        + incongruence detection (tone ≠ words)
        ↓
4. InterpretationEngine — SECOND-KNOWLEDGE-BRAIN.md RAG retrieval
                          + Claude API empathy report (partner-facing NL guidance)
                          + safety gate: distress > 0.8 → counseling recommendation
        ↓
Output: Structured empathy report + actionable communication guidance
```

---

## Module List (`agent/modules/`)

| File | Responsibility |
|------|---------------|
| `audio_analyzer.py` | Real-time audio feature extraction: MFCC 40-coeff + Δ + ΔΔ + chroma + spectral + F0 pyin (85–180 Hz male range) + wav2vec2-base 768-dim + speech_rate + pause_ratio + brevity_index + flat_affect_score |
| `visual_analyzer.py` | MediaPipe FaceMesh 468-landmark analysis: Action Units (AU) + eye-contact proxy + microexpression detection (<200ms onset) + suppression score |
| `behavior_classifier.py` | 8-class male communication pattern classifier: rule-based heuristics + SVM ensemble + Gottman/Attachment/MRNI framework scoring + incongruence decoder + safety gate |
| `interpretation_engine.py` | SECOND-KNOWLEDGE-BRAIN RAG + Claude API partner-facing empathy report + FALLBACK_INTERPRETATIONS + harm prevention scan + counseling recommendation trigger |

---

## Tools List (`agent/tools/` included in `agent/modules/` or `agent/`)

| File | Responsibility |
|------|---------------|
| `agent/tools/` | N/A — tools are in project-root `tools/` per architecture spec |

---

## HuggingFace Models

| Model ID | Task | Why Chosen |
|----------|------|-----------|
| `facebook/wav2vec2-base` | Prosodic + paralinguistic audio embeddings (768-dim) | Pre-trained on 960h LibriSpeech; captures fine-grained vocal affect markers; top-ranked on SUPERB benchmark |
| `j-hartmann/emotion-english-distilroberta-base` | 7-class emotion classification from text transcript | 66% F1 on SemEval GoEmotions; best single-model emotion classifier on HF Hub for English |
| `openai/whisper-large-v3` | Speech-to-text transcription with word timestamps | WER 2.7% on LibriSpeech clean; multilingual; free model on HF Hub |
| `BAAI/bge-large-en-v1.5` | Text embedding for SECOND-KNOWLEDGE-BRAIN RAG retrieval | MTEB #1 English retrieval at 63.98; normalised cosine similarity |
| `BAAI/bge-reranker-large` | Cross-encoder reranking of retrieved knowledge passages | BEIR NDCG@10 improves +3pp vs bi-encoder alone |
| `facebook/bart-large-cnn` | Summarisation of retrieved research passages before LLM synthesis | ROUGE-L 44.16 on CNN/DailyMail; ideal for abstractive compression |

---

## LLM API Integration

**Provider priority:** Claude (`claude-opus-4-8`) → OpenAI (`gpt-4o`) → Ollama (`llama3`)

| Use Case | Provider | Prompt Type |
|----------|----------|-------------|
| Partner-facing empathy report | Claude (primary) | Structured JSON output: narrative / framework_insights / guidance_steps / urgency_level |
| Incongruence explanation | Claude | Short NL explanation of tone–word mismatch |
| Counseling recommendation text | Claude | Safety-gate triggered, empathic, non-alarmist |
| Offline / privacy mode | Ollama | Same prompts, local llama3 |

---

## Knowledge Crawl Sources

| Source | Query | Frequency |
|--------|-------|-----------|
| ArXiv `cs.CL` | "male communication emotion recognition" | Weekly |
| ArXiv `cs.CV` | "facial action unit recognition gender" | Weekly |
| ArXiv `cs.SD` | "speech emotion recognition gender differences" | Weekly |
| Semantic Scholar | "stoicism emotional suppression men psychology" | Weekly |
| Semantic Scholar | "Gottman stonewalling male relationship conflict" | Weekly |
| Semantic Scholar | "attachment theory avoidant males" | Weekly |
| Semantic Scholar | "masculine norms inventory communication" | Weekly |
| Semantic Scholar | "humor deflection emotional avoidance men" | Weekly |

**Update frequency:** Weekly (Sunday 02:00 local time) via APScheduler

---

## Supporting Tools (`tools/`)

| File | Responsibility |
|------|---------------|
| `tools/knowledge_updater.py` | ArXiv XML API + Semantic Scholar Graph API crawl → score by recency×relevance → SHA256 dedup → append to SECOND-KNOWLEDGE-BRAIN.md; APScheduler weekly |
| `tools/llm_client.py` | Unified Claude/OpenAI/Ollama client; exponential backoff; streaming; PRIVACY_MODE env var; cost tracking per call |
| `tools/hf_model_manager.py` | Singleton lazy-loader for all 6 HF models; CUDA auto-detect; 600s idle unload timer; TF-IDF fallback encode |

---

## Active Development Tasks

- [ ] Phase 0: Architecture + file scaffolding (this file)
- [ ] Phase 1: `audio_analyzer.py` — MFCC + F0 male range + wav2vec2 + brevity + flat_affect
- [ ] Phase 1: `visual_analyzer.py` — FaceMesh AU + eye-contact + microexpression
- [ ] Phase 2: `behavior_classifier.py` — 8-class SVM ensemble + framework scoring
- [ ] Phase 2: `interpretation_engine.py` — RAG + Claude empathy report + safety gates
- [ ] Phase 3: `memory_manager.py` + `orchestrator.py` + `main.py`
- [ ] Phase 4: `hf_model_manager.py` + `llm_client.py` + `knowledge_updater.py`
- [ ] Phase 5: SECOND-KNOWLEDGE-BRAIN.md seed + first crawl run
- [ ] Phase 6: Docker + tests
- [ ] Phase 7: progression.json update
