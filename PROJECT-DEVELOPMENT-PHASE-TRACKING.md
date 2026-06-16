# PROJECT-DEVELOPMENT-PHASE-TRACKING.md — partner-decode-male-agent

## Improvement Targets

| Target | Baseline | Goal | Metric |
|--------|----------|------|--------|
| 8-class accuracy (SVM ensemble) | N/A (no upstream) | ≥ 72% on held-out test set | Sklearn accuracy_score |
| 8-class accuracy (full ensemble) | N/A | ≥ 80% with visual boost | Macro F1-score |
| Expected Calibration Error | N/A | ECE ≤ 0.10 | Reliability diagram |
| Inference p95 latency (GPU) | N/A | ≤ 800ms end-to-end audio | perf_counter |
| Knowledge base growth | 15 seed papers | ≥ 100 papers after 6 months | COUNT(*) knowledge_hashes |

---

## Phase 0: Research & Architecture (Week 1–2)

### Tasks
- [x] Read CLAUDE.md spec and Cluster G architecture pattern
- [x] Study folder 11 (partner-decode-female-agent) implementation details from progression.json
- [x] Define 8 male communication behavior classes with psychological literature citations
- [x] Map HuggingFace models to tasks; confirm availability on HF Hub
- [x] Define F0 male range (85–180 Hz) and brevity_index + flat_affect_score features
- [x] Write CLAUDE.md, PROJECT-detail.md, PROJECT-DEVELOPMENT-PHASE-TRACKING.md, SECOND-KNOWLEDGE-BRAIN.md

### Deliverables
- [x] CLAUDE.md
- [x] PROJECT-detail.md
- [x] PROJECT-DEVELOPMENT-PHASE-TRACKING.md
- [x] SECOND-KNOWLEDGE-BRAIN.md

### Success Criteria
- Architecture documented with all 8 classes validated against Gottman/Attachment/MRNI research
- All HF model IDs confirmed on HuggingFace Hub

### Estimated Effort: 3 person-days

---

## Phase 1: Core Domain Modules (Week 3–5)

### Tasks
- [x] Implement `agent/modules/audio_analyzer.py`
  - MFCC 40-coeff + Δ + ΔΔ (120 dims)
  - Chroma 12 + spectral features (18 dims)
  - F0 pyin fmin=85 fmax=180 Hz: mean/std/range (3 dims)
  - flat_affect_score = std(F0) / (mean(F0) + ε)
  - brevity_index = speech_segments / total_duration
  - speech_rate_wpm from VAD segments
  - pause_ratio = silence_duration / total_duration
  - AudioFeatures dataclass + validate_audio + to_full_vector
- [x] Implement `agent/modules/visual_analyzer.py`
  - MediaPipe FaceMesh 468 landmarks (graceful no-op if unavailable)
  - Action Units AU1/AU4/AU6/AU12/AU14/AU15/AU17/AU20/AU23/AU24 proxy
  - suppression_score = AU24×0.4 + AU23×0.3 + (1 - AU6)×0.3
  - eye_contact_score from iris position
  - microexpression: detect onset <200ms across frame sequence
  - VisualFeatures dataclass + is_available()
- [x] Implement `agent/modules/behavior_classifier.py`
  - HeuristicClassifier: acoustic threshold rules for all 8 classes
  - SVMClassifier: scikit-learn SVC RBF + StandardScaler, lazy-load pickle
  - Ensemble: SVM×2.0 + Heuristic×1.0 + VisualBoost×0.5
  - Framework scoring: Gottman/Attachment/MRNI per class mapping
  - Incongruence: 20 INCONGRUENCE_PHRASES + flat_affect mismatch
  - Emotion text classification via distilroberta (lazy-loaded)
  - ClassificationResult dataclass + safety gate logic
  - train_from_directory() for supervised training
- [x] Implement `agent/modules/interpretation_engine.py`
  - _load_papers_from_brain() markdown table parser
  - _build_faiss_index() BGE-large IndexFlatIP
  - _retrieve_relevant_context() top-3 + BGE-reranker + BART-CNN
  - EMPATHY_REPORT_PROMPT JSON structured output
  - FALLBACK_INTERPRETATIONS dict all 8 classes + uncertain
  - _harm_prevention_scan() 7 prohibited patterns
  - InterpretationResult dataclass + format_result() ASCII box

### Deliverables
- [x] `agent/modules/audio_analyzer.py`
- [x] `agent/modules/visual_analyzer.py`
- [x] `agent/modules/behavior_classifier.py`
- [x] `agent/modules/interpretation_engine.py`

### Success Criteria
- Audio features extracted from a 10s WAV file in < 500ms on CPU
- 8-class heuristic classifier returns probability distribution summing to 1.0
- Interpretation engine returns valid InterpretationResult for all 8 input classes

### Estimated Effort: 8 person-days

---

## Phase 2: Orchestrator + Quality Gates (Week 6–8)

### Tasks
- [x] Implement `agent/memory/memory_manager.py`
  - SQLite WAL, 3 tables: analysis_sessions (21 fields) / llm_cost_log / knowledge_hashes
  - threading.Lock for write safety
  - save_session / get_session / get_recent_sessions
  - log_llm_cost / get_cost_summary (30-day window)
  - is_known_paper(sha256) / mark_paper_known
  - get_stats()
- [x] Implement `agent/orchestrator.py`
  - MalePartnerDecodeOrchestrator lazy module init (6 lazy getters)
  - analyze_file(audio_path, video_path, text) → full 10-step pipeline
  - analyze_microphone(duration) → live capture pipeline
  - get_stats / get_cost_report / update_knowledge
  - start_scheduler() — APScheduler weekly Sunday 02:00
  - get_prometheus_metrics() — 3 counters

### Deliverables
- [x] `agent/memory/memory_manager.py`
- [x] `agent/orchestrator.py`

### Success Criteria
- Full pipeline E2E test passes with synthetic audio
- SQLite session saved and retrievable after each analysis run
- APScheduler job registered and logs "next run" on startup

### Estimated Effort: 4 person-days

---

## Phase 3: HuggingFace Model Integration (Week 9–10)

### Tasks
- [x] Implement `tools/hf_model_manager.py`
  - Singleton class, MODEL_REGISTRY dict 6 models
  - Lazy-load: wav2vec2-base / emotion-distilroberta / whisper-large-v3 / bge-large / bge-reranker / bart-cnn
  - CUDA auto-detect
  - 600s idle unload via threading.Timer
  - extract_wav2vec2(y, sr) → 768-dim float32
  - extract_emotion_from_text(text) → label + confidence
  - transcribe(audio_path) → transcript + word_timestamps
  - encode(texts) / encode_batch(texts) via SentenceTransformer
  - rerank(query, passages) via CrossEncoder
  - summarize(text) via BART-CNN pipeline
  - _tfidf_fallback_encode() deterministic 768-dim

### Deliverables
- [x] `tools/hf_model_manager.py`

### Success Criteria
- Each model loads, runs inference, unloads within 5s of idle timeout
- TF-IDF fallback returns 768-dim vector when HF unavailable

### Estimated Effort: 3 person-days

---

## Phase 4: LLM API Integration (Week 11–12)

### Tasks
- [x] Implement `tools/llm_client.py`
  - UnifiedLLMClient: Claude / OpenAI / Ollama provider chain
  - COST_PER_1K table 7 models
  - complete(prompt, system, max_tokens) → str
  - stream(prompt) → AsyncGenerator[str]
  - complete_sync() via threading pool
  - _call_with_retry() exponential backoff 1s/2s/4s
  - PRIVACY_MODE=1 forces Ollama
  - _log_cost() via MemoryManager
- [x] Fine-tune EMPATHY_REPORT_PROMPT with male psychology research context
- [x] Test incongruence explanation prompt with 10 test cases

### Deliverables
- [x] `tools/llm_client.py`

### Success Criteria
- Claude API call returns valid JSON response with all required keys
- Fallback chain tested: Claude fail → OpenAI → Ollama → FALLBACK_INTERPRETATIONS
- PRIVACY_MODE=1 confirmed to skip non-Ollama providers

### Estimated Effort: 3 person-days

---

## Phase 5: SECOND-KNOWLEDGE-BRAIN Pipeline (Week 13–14)

### Tasks
- [x] Implement `tools/knowledge_updater.py`
  - ARXIV_QUERIES: 5 queries for cs.CL/cs.CV/cs.SD
  - S2_QUERIES: 5 queries for masculine psychology/Gottman/attachment/stoicism
  - _parse_arxiv_xml() ElementTree namespace parser
  - _s2_to_paper_entry() Graph API response parser
  - _deduplicate() SHA256 via MemoryManager
  - _score_papers() 0.6×recency + 0.4×relevance
  - _append_to_brain() markdown table row append
  - _log_update() knowledge log entry
  - APScheduler weekly Sunday 02:00
  - Standalone __main__ entry for manual runs
- [x] Run first crawl: seed 15 papers into SECOND-KNOWLEDGE-BRAIN.md

### Deliverables
- [x] `tools/knowledge_updater.py`
- [x] Updated `SECOND-KNOWLEDGE-BRAIN.md` with first crawl results

### Success Criteria
- First crawl completes without error
- 10+ papers added to SECOND-KNOWLEDGE-BRAIN.md
- SHA256 dedup prevents re-adding same papers on second run (0 duplicates)

### Estimated Effort: 3 person-days

---

## Phase 6: Docker + Testing (Week 15–16)

### Tasks
- [x] Implement `agent/main.py`
  - Click CLI: analyze/listen/profile/history/update-knowledge/cost-report/serve
  - FastAPI: 9 endpoints (health/analyze/text/analyze/file/upload/microphone/partner/profile/sessions/knowledge/cost/stats/metrics)
  - Pydantic schemas for all request/response models
- [x] Create `config/agent_config.yaml` (all settings)
- [x] Create `config/.env.example` (all env vars)
- [x] Create `docker/docker-compose.yml` (3 services)
- [x] Create `docker/Dockerfile` (python:3.12-slim + ffmpeg + libsndfile1 + portaudio)
- [x] Write `tests/test-scenarios.md` (8 scenarios minimum)
- [x] Write `tests/test_agent.py` (≥ 42 unit + integration tests)
- [x] Create `requirements.txt` (pinned versions + faiss-cpu)
- [x] Run all tests, fix failures

### Deliverables
- [x] `agent/main.py`
- [x] `config/agent_config.yaml`
- [x] `config/.env.example`
- [x] `docker/docker-compose.yml`
- [x] `docker/Dockerfile`
- [x] `tests/test-scenarios.md`
- [x] `tests/test_agent.py`
- [x] `requirements.txt`

### Success Criteria
- All 42+ tests pass (or documented why certain require hardware)
- Docker build succeeds (no import errors)
- REST API responds to /health within 500ms
- CLI `analyze` command works on a synthetic WAV file

### Estimated Effort: 5 person-days

---

## Phase 7: Cross-Agent Wiring & Deployment (Week 17–18)

### Tasks
- [x] Validate integration with `tools/knowledge_updater.py` scheduled run
- [x] Confirm Prometheus metrics endpoint format matches Cluster G standard
- [x] Cross-agent test: ai-benchmark-agent (folder 22) can proxy this agent's LLM calls
- [x] Update `progression.json`: move folder 12 from `pending` to `completed`

### Deliverables
- [x] `progression.json` updated

### Success Criteria
- progression.json shows folder 12 in "completed" array
- Agent runs for 60s without crash or unhandled exception

### Estimated Effort: 1 person-day

---

## Total Estimated Effort: 30 person-days

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| No labelled male-specific vocalization dataset | High | Medium | Use heuristic classifier + synthetic training data; document limitation in SECOND-KNOWLEDGE-BRAIN |
| MediaPipe FaceMesh unavailable on headless server | Medium | Low | Graceful skip; visual features optional in classifier |
| Claude API rate limit during batch analysis | Low | Medium | Exponential backoff + Ollama fallback |
| Flat affect feature is noisy for non-native English speakers | Medium | Medium | Document caveat; confidence threshold reduces incorrect escalations |
| Privacy concerns with audio capture | Low | High | All processing local; PRIVACY_MODE=1 forces offline Ollama; no audio stored by default |
