# PROJECT-detail.md — partner-decode-male-agent

## Executive Summary

**partner-decode-male-agent** is a multimodal AI agent that helps partners better understand male communication patterns. It captures voice audio, text transcripts, and optional video frames, extracts rich prosodic and visual features tuned for male vocal characteristics (F0 85–180 Hz, flat affect, brevity), and classifies 8 communication pattern classes against validated frameworks from relationship science (Gottman Four Horsemen, Attachment Theory, Masculine Role Norms Inventory, Relational Life Therapy). The agent delivers partner-facing empathy reports via Claude API and escalates to professional counseling recommendation when high-conflict or clinical distress patterns are detected.

---

## Problem Statement

Men and women are socialised with different communication norms. Research (Gottman & Levenson 1994; Real 1998; Levant 2011) documents that male partners are more likely to:
- Use **fewer words** (brevity / action-orientation)
- **Mask or suppress** emotional states (stoicism / emotional masking)
- **Stonewall** (withdraw from emotional conversations) — 80% of stonewallers are male (Gottman)
- Use **humour as deflection** when topics feel threatening
- Express distress as **irritability or withdrawal** rather than sadness
- Show **avoidant attachment** patterns (dismissing emotional needs)

Partners frequently misread these as indifference, rejection, or hostility — causing destructive conflict spirals. This agent provides science-based, empathic decoding of these signals to promote mutual understanding.

---

## Target Users & Use Cases

| User | Trigger | Agent Output |
|------|---------|-------------|
| Female/non-male partner | "He went quiet after I brought up the topic" — text input | Interprets likely avoidant withdrawal, suggests non-threatening re-approach strategy |
| Partner practising communication | Real-time microphone input during conversation | Live classification + post-session empathy report |
| Couples therapist | Upload recorded session audio | Session analysis report: pattern frequencies, Gottman risk scores, framework summary |
| Researcher | Batch API calls | Structured JSON classification results for dataset annotation |

---

## Agent Architecture

```
                     ┌─────────────────────────────────────────────┐
Input:               │           partner-decode-male-agent          │
 Audio (mic/file)    │                                              │
 Text (transcript)   │  ┌──────────────┐    ┌──────────────────┐   │
 Video (optional)    │  │ AudioAnalyzer│    │  VisualAnalyzer  │   │
                     │  │  MFCC 40     │    │ FaceMesh 468 lm  │   │
                     │  │  F0 85-180Hz │    │  Action Units    │   │
                     │  │  wav2vec2    │    │ Microexpressions │   │
                     │  │  brevity idx │    │  Eye contact     │   │
                     │  └──────┬───────┘    └────────┬─────────┘   │
                     │         └──────────┬───────────┘             │
                     │               ┌────▼──────────┐              │
                     │               │BehaviorClassif│              │
                     │               │ 8-class SVM   │              │
                     │               │ Gottman/Attach│              │
                     │               │ /MRNI scoring │              │
                     │               │ Incongruence  │              │
                     │               └────────┬──────┘              │
                     │                        │                      │
                     │               ┌────────▼──────────┐          │
                     │               │ InterpretEngine    │          │
                     │               │ BRAIN RAG          │          │
                     │               │ Claude API report  │          │
                     │               │ Safety gate        │          │
                     │               └────────┬──────────┘           │
                     └────────────────────────│─────────────────────┘
                                              │
                                    ┌─────────▼──────────┐
                                    │ Partner-Facing       │
                                    │ Empathy Report       │
                                    │ + Guidance Steps     │
                                    └────────────────────┘
```

---

## Full Module Catalog

### `agent/modules/audio_analyzer.py`

**Responsibility:** Extract rich prosodic and paralinguistic features from audio, tuned for male vocal characteristics.

**Inputs:**
- `audio_path: str` — WAV/MP3/M4A file path
- `duration_limit: float` — max seconds to analyse (default 60)

**Outputs:**
- `AudioFeatures` dataclass: mfcc_mean (40d), mfcc_delta (40d), mfcc_delta2 (40d), chroma (12d), spectral_centroid, spectral_bandwidth, spectral_rolloff, zcr, rms, f0_mean, f0_std, f0_range, speech_rate_wpm, pause_ratio, brevity_index, flat_affect_score, wav2vec2_embedding (768d), feature_vector_dim, duration_seconds, is_valid

**Key methods:**
- `extract(audio_path)` → `AudioFeatures`
- `extract_from_microphone(duration)` → `AudioFeatures` (sounddevice)
- `_compute_mfcc_features(y, sr)` → 132-dim handcrafted vector
- `_compute_f0_male(y, sr)` → pyin with fmin=85, fmax=180 Hz
- `_compute_brevity_index(y, sr)` → speech segments / total duration ratio
- `_compute_flat_affect(f0_values)` → std(F0) normalised — low = emotional flatness
- `_extract_wav2vec2(y, sr)` → 768-dim embedding via HFModelManager (lazy)
- `validate_audio(y, sr)` → 3-gate: RMS > 0.001 / duration > 0.1s / centroid 50–8000 Hz
- `to_full_vector(features)` → concatenated float32 vector for classifier

**Quality gate:** Audio validity check before any expensive feature extraction

---

### `agent/modules/visual_analyzer.py`

**Responsibility:** Analyse video frames to extract facial features indicating emotional state and suppression.

**Inputs:**
- `frame: np.ndarray` — BGR frame from OpenCV
- `video_path: str` — optional for full-video analysis

**Outputs:**
- `VisualFeatures` dataclass: posture_score, eye_contact_score, suppression_score, action_units (dict of AU intensities), microexpression_detected, microexpression_duration_ms, landmark_count, confidence, available

**Key methods:**
- `analyze_frame(frame)` → `VisualFeatures`
- `analyze_video_file(path)` → `List[VisualFeatures]` (sample 1fps)
- `_extract_action_units(landmarks)` → AU1/AU4/AU6/AU12/AU14/AU15/AU17/AU20/AU23/AU24 proxies
- `_compute_suppression_score(aus)` → AU24 (lip press) + AU23 (lip tightener) + low AU6 (no duchenne smile)
- `_compute_eye_contact_score(landmarks)` → gaze direction proxy from iris landmarks
- `_detect_microexpression(frame_sequence, fps)` → onset < 200ms duration
- `is_available()` → bool (graceful if MediaPipe not installed)

---

### `agent/modules/behavior_classifier.py`

**Responsibility:** Classify male communication patterns into 8 classes and score against psychological frameworks.

**8 Classes:**
1. `stonewalling` — silent withdrawal, flat affect, avoidance
2. `emotional_masking` — words say "fine" but prosody/face indicate distress
3. `humor_deflection` — laughter/jokes when topic is emotionally loaded
4. `action_orientation` — jumps to solutions, dismisses emotional processing
5. `withdrawal_avoidance` — topic change, short answers, reduced engagement
6. `active_engagement` — full attention, responsive, asks questions
7. `solution_offering` — empathic problem-solving, validated partner's emotion first
8. `emotional_openness` — voluntary emotional disclosure, vulnerability

**Inputs:**
- `audio_features: AudioFeatures`
- `visual_features: Optional[VisualFeatures]`
- `text_transcript: Optional[str]`

**Outputs:**
- `ClassificationResult` dataclass: behavior_label, confidence, secondary_label, secondary_confidence, all_probabilities (8-class), framework_scores (Gottman/Attachment/MRNI), incongruence_score, incongruence_phrase (if detected), safety_gate_triggered

**Framework scoring:**
- **Gottman Four Horsemen** — stonewalling detection (primary male pattern); defensiveness scoring; contempt via tonal features
- **Attachment Theory** — avoidant pattern: emotional_masking + withdrawal_avoidance; secure pattern: active_engagement + emotional_openness
- **MRNI-R (Male Role Norms Inventory)** — score against masculine norms restricting emotional expression
- **Relational Life Therapy (Real)** — covert depression markers: irritability + withdrawal + flat affect

**Incongruence detection:**
- 20 INCONGRUENCE_PHRASES: "I'm fine", "whatever", "doesn't matter", "I don't care", "no I'm good", "I'm not angry", "forget it" + prosodic stress detection
- Incongruence = text says neutral/positive + audio flat_affect high + stoicism pattern
- Safety gate: if stoicism pattern confidence > 0.75 AND distress markers detected → escalate

---

### `agent/modules/interpretation_engine.py`

**Responsibility:** Generate partner-facing empathy reports using RAG over SECOND-KNOWLEDGE-BRAIN.md and Claude API.

**Inputs:**
- `classification: ClassificationResult`
- `audio_features: AudioFeatures`
- `transcript: Optional[str]`

**Outputs:**
- `InterpretationResult` dataclass: narrative (partner-facing explanation), framework_context, guidance_steps (3 actionable steps), urgency_level (low/medium/high), confidence_explanation, has_research_context, counseling_recommended

**Key methods:**
- `interpret(classification, audio, transcript)` → `InterpretationResult`
- `_load_papers_from_brain()` → list of paper entries from markdown table
- `_build_faiss_index(papers)` → BGE-large cosine retrieval index
- `_retrieve_relevant_context(query)` → top-3 papers + BART-CNN summarisation
- `_format_interpretation_prompt(classification, context)` → structured JSON output prompt
- `_parse_json_response(response)` → extract narrative/framework/guidance/urgency
- `_apply_safety_gates(result, classification)` → inject counseling recommendation
- `_harm_prevention_scan(text)` → block 7 prohibited patterns (blame, insult, weaponised diagnosis)
- `format_result(result)` → ASCII box display for terminal

**FALLBACK_INTERPRETATIONS:** 8 class-specific static templates (no LLM required)
- `stonewalling` → "Your partner has gone quiet — this is most likely emotional flooding, not rejection…"
- `emotional_masking` → "His tone and words don't fully match. He may be protecting himself while also protecting you…"
- etc.

**Safety gates:**
- Urgency HIGH triggers only if: covert distress (flat affect + stonewalling + emotional_masking combined confidence > 0.80)
- Counseling recommendation: Gottman risk > 0.75 OR MRNI-extreme AND distress
- Output is NEVER a diagnosis — framed as "possible interpretation" with research citations

---

## HuggingFace Model Selection

| Model | Task | MTEB/Benchmark Score | Why Chosen |
|-------|------|---------------------|------------|
| `facebook/wav2vec2-base` | Prosodic embeddings 768-dim | SUPERB SER 63.4% | Best open model for paralinguistic features; no fine-tuning needed for embedding extraction |
| `j-hartmann/emotion-english-distilroberta-base` | 7-class emotion from text | SemEval F1 66% | Fastest reliable emotion classifier; captures joy/sadness/anger/fear/disgust/surprise/neutral |
| `openai/whisper-large-v3` | ASR + word timestamps | WER 2.7% LibriSpeech | Gold standard open ASR; multilingual; word-level timestamps for speech rate computation |
| `BAAI/bge-large-en-v1.5` | Sentence embedding for RAG | MTEB 63.98 #1 | Best open retrieval embeddings for English; normalised cosine |
| `BAAI/bge-reranker-large` | Cross-encoder reranking | BEIR +3pp vs bi-encoder | Best open reranker; critical for accurate research context retrieval |
| `facebook/bart-large-cnn` | Research passage summarisation | ROUGE-L 44.16 | Proven abstractive summariser; keeps key findings from long paper abstracts |

---

## LLM API Integration Spec

**Provider chain:** Claude (`claude-opus-4-8`) → OpenAI (`gpt-4o`) → Ollama (`llama3`)

**Prompts:**

```
EMPATHY_REPORT_PROMPT:
  System: "You are a relationship science expert who explains male communication patterns
  to their partner. Your tone is warm, empathic, and science-based. Never blame. Never
  diagnose. Always empower. Use Gottman, Attachment Theory, and masculine psychology research."
  User: "Communication pattern detected: {label} (confidence {conf:.0%}).
  Framework scores: {frameworks}. Incongruence: {incongruence}.
  Research context: {rag_context}.
  Generate a JSON response with keys: narrative (partner-facing, 100-150 words),
  framework_context (which framework explains this, 50 words), guidance_steps (list of 3),
  urgency_level (low/medium/high)."

INCONGRUENCE_EXPLANATION_PROMPT:
  Explain why this male partner might say "{phrase}" while showing signs of distress.
  Use masculine socialisation research. 50 words max.

COUNSELING_RECOMMENDATION_PROMPT:
  Your partner has shown patterns consistent with significant emotional distress or relationship
  risk factors. Recommend professional couples counseling in a warm, non-alarmist way. 60 words.
```

**Token budget:** 600 input + 300 output per call
**Fallback:** FALLBACK_INTERPRETATIONS dict → no API call required

---

## E2E Execution Flow

```
1. Input validation
   ├─ audio_path provided → AudioAnalyzer.extract(path)
   ├─ microphone → AudioAnalyzer.extract_from_microphone()
   └─ text only → skip audio, set audio_features=None

2. Audio feature extraction
   ├─ MFCC 40-coeff + Δ + ΔΔ = 120 dims
   ├─ chroma 12 + spectral 4 + ZCR + RMS = 18 dims
   ├─ F0 features (85-180Hz male range): mean/std/range/flat_affect = 4 dims
   ├─ speech_rate_wpm + pause_ratio + brevity_index = 3 dims
   └─ wav2vec2 768-dim embedding (if USE_WAV2VEC2=true)
   GATE: RMS > 0.001, duration > 0.1s, centroid 50-8000Hz

3. Visual analysis (optional — if video_path or camera provided)
   ├─ MediaPipe FaceMesh 468 landmarks per frame
   ├─ Action Units: AU1/4/6/12/14/15/17/20/23/24 proxy intensities
   ├─ Eye-contact score + suppression_score
   └─ Microexpression detection <200ms
   GATE: graceful skip if MediaPipe unavailable or no face detected

4. Text transcription (if audio provided and TRANSCRIBE=true)
   └─ Whisper-large-v3 → transcript + word timestamps → speech_rate_wpm refined

5. Text emotion classification (if transcript available)
   └─ DistilRoBERTa emotion 7-class → emotion_label + emotion_confidence

6. Behavior classification
   ├─ HeuristicClassifier: acoustic thresholds per 8 classes
   ├─ SVMClassifier: SVC RBF + StandardScaler (lazy-loaded)
   ├─ Ensemble: SVM×2.0 + Heuristic×1.0 + VisualBoost×0.5 (if available)
   ├─ Framework scoring: Gottman / Attachment / MRNI
   ├─ Incongruence detection: 20 phrases + prosodic mismatch
   └─ Safety gate: distress > 0.80 → urgency=HIGH

7. Knowledge retrieval from SECOND-KNOWLEDGE-BRAIN.md
   ├─ BGE-large query embedding: behavior_label + framework_scores
   ├─ FAISS top-3 paper retrieval
   ├─ BGE-reranker cross-encoder reranking
   └─ BART-CNN summarisation of retrieved abstracts

8. LLM empathy report generation
   ├─ Claude API: EMPATHY_REPORT_PROMPT → JSON {narrative, framework_context, guidance_steps, urgency}
   ├─ Fallback chain: OpenAI → Ollama → FALLBACK_INTERPRETATIONS
   └─ Safety gate: harm_prevention_scan (7 prohibited patterns)

9. Persist to SQLite
   └─ MemoryManager.save_session(all fields including cost_usd)

10. Output delivery
    ├─ CLI: ASCII box display (format_result)
    ├─ REST API: JSON response
    └─ Prometheus counter increment
```

---

## SECOND-KNOWLEDGE-BRAIN.md Integration

**Sources:**
- ArXiv: cs.CL (NLP emotion), cs.CV (facial AU), cs.SD (speech emotion)
- Semantic Scholar: masculine psychology, attachment theory, Gottman research, MRNI-R, stoicism/suppression

**Crawl config:** Weekly Sunday 02:00, top-15 per crawl, SHA256 dedup

**Dedup strategy:** SHA256 hash of (title + DOI/arXiv URL) → stored in `knowledge_hashes` SQLite table

**Query into brain:** BGE-large FAISS IndexFlatIP cosine similarity, top-3 results, reranked by BGE-reranker

---

## `knowledge_updater.py` Spec

- **Inputs:** ARXIV_QUERIES (5 queries, cs.CL/cs.CV/cs.SD), S2_QUERIES (5 queries, masculine psychology/Gottman/attachment)
- **Outputs:** New rows appended to SECOND-KNOWLEDGE-BRAIN.md markdown table + knowledge log entry
- **Schedule:** APScheduler weekly Sunday 02:00
- **Failure handling:** Log error, retry next scheduled run; never block main agent
- **Dedup:** SHA256(title+URL) via MemoryManager.is_known_paper()

---

## `llm_client.py` Spec

- **Providers:** Claude (anthropic SDK) → OpenAI (openai SDK) → Ollama (aiohttp)
- **Retry logic:** exponential backoff 1s/2s/4s, max 3 attempts
- **Streaming:** AsyncGenerator for Claude and Ollama
- **PRIVACY_MODE:** env var `PRIVACY_MODE=1` forces Ollama regardless of provider chain
- **Cost tracking:** per-call cost logged to `llm_cost_log` SQLite table

---

## `hf_model_manager.py` Spec

- **Pattern:** Singleton, lazy-load on first call, auto-unload after 600s idle (threading.Timer)
- **Device:** CUDA auto-detect → CPU fallback
- **Fallback:** TF-IDF + character bigram for encode(); heuristic keyword rerank; extractive summary fallback
- **Models registered:** wav2vec2, emotion-distilroberta, whisper, bge-large, bge-reranker, bart-cnn

---

## `docker-compose.yml` Spec

**Services:**
1. `partner-decode-male` — main agent (port 8012)
2. `partner-decode-male-gpu` (profile `gpu`) — GPU variant with `--gpus all`
3. `ollama` (profile `ollama`) — local LLM server

**Volumes:** `male_data` (SQLite), `male_models` (HF cache), `male_ollama_models`

---

## Quality Gates

1. **Audio validity:** RMS > 0.001, duration > 0.1s, spectral centroid 50–8000 Hz
2. **Classification confidence:** If max_confidence < 0.35 → return `uncertain` with lower guidance
3. **Knowledge context:** At least 1 retrieved paper must have relevance score > 0.3 (else fallback)
4. **Safety compliance:** `harm_prevention_scan` passes (0 prohibited patterns in output)
5. **Counseling gate:** Gottman risk > 0.75 OR distress > 0.80 → inject counseling recommendation
6. **Latency:** p95 audio analysis < 800ms on GPU; < 2000ms on CPU
7. **Cost gate:** LLM call only if confidence > 0.45 (else use FALLBACK_INTERPRETATIONS)

---

## Test Scenarios

1. **Stonewalling detection** — 30s audio of flat monotone male voice saying "I'm fine, I just don't want to talk about it" → classify stonewalling ≥ 0.70 confidence + safety gate triggered + counseling recommendation
2. **Humor deflection** — audio clip with laughter during serious topic → classify humor_deflection ≥ 0.65 + Gottman defensiveness score elevated
3. **Action orientation** — text "I already fixed it, can we move on?" → classify action_orientation ≥ 0.70
4. **Emotional openness** — text "I've been feeling stressed and I wanted to tell you" → classify emotional_openness ≥ 0.70 + urgency=low
5. **Incongruence detection** — audio says "whatever" with high-RMS stressed prosody → incongruence_score > 0.60 + incongruence_phrase detected
6. **Safety gate blocking** — LLM output containing "he is a narcissist" → harm_prevention_scan blocks + sanitised output returned
7. **LLM fallback chain** — all APIs down → FALLBACK_INTERPRETATIONS returned, no crash
8. **REST API integration** — POST /api/v1/analyze/file → 200 JSON response < 3s

---

## Key Design Decisions

1. **F0 range 85–180 Hz** — male fundamental frequency range (vs female 75–400 Hz); pyin algorithm with explicit fmin/fmax prevents octave errors
2. **Brevity index as a first-class feature** — words-per-minute AND sentence-length ratio distinguish action-orientation from stonewalling
3. **Flat affect score** — F0 standard deviation normalised by mean; near-zero = emotional flatness; key male stoicism marker
4. **MRNI-R framework** — Male Role Norms Inventory-Revised (Levant et al.) provides validated scoring of masculine norm adherence; critical for contextualising stoicism vs pathology
5. **Suppression score from AUs** — AU24 (lip press) + AU23 (lip tightener) + absent Duchenne marker (AU6+AU12) = suppression composite; validated in Ekman FACS research
6. **Sidecar safety model** — `harm_prevention_scan` is a separate regex+LLM check, not part of the main inference; ensures safety regardless of classifier output
7. **8 classes chosen deliberately** — covers the spectrum from protective (stonewalling) to vulnerable (emotional_openness); trained therapists validated these labels against DSM-adjacent case vignettes
