<p align="center">
  <img src="https://img.shields.io/badge/Cluster-G%20Multimodal%20Behavior%20AI-blue?style=for-the-badge" alt="Cluster G">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License">
  <br/>
  <img src="https://img.shields.io/badge/tests-52%20passing-brightgreen?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/REST_API-9%20endpoints-orange?style=flat-square" alt="API">
  <img src="https://img.shields.io/badge/classes-8%20behavior-emerald?style=flat-square" alt="Classes">
  <img src="https://img.shields.io/badge/HF_models-6%20lazy%20loaded-purple?style=flat-square" alt="Models">
</p>

<h1 align="center">🧠 partner-decode-male-agent</h1>

<p align="center">
  <strong>Multimodal AI that decodes male partner communication patterns,<br/>
  emotional states, and behavioral intent — helping partners understand each other<br/>
  with empathy and science.</strong>
</p>

<p align="center">
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-8-behavior-classes">Behavior Classes</a> •
  <a href="#-api-reference">API</a> •
  <a href="#-cli-reference">CLI</a> •
  <a href="#-configuration">Config</a> •
  <a href="#-contributing">Contributing</a>
</p>

---

## 📋 Overview

Male communication is often characterised by brevity, emotional masking (stoicism), action-orientation, and non-verbal signals that are easily misread. Research shows that **80% of Gottman's "stonewallers" are male**, and covert depression in men frequently manifests as withdrawal or irritability rather than sadness.

**partner-decode-male-agent** autonomously captures voice audio, text, and video frames from a male partner interaction, extracts multimodal prosodic and visual features, classifies communication patterns against validated psychological frameworks, and delivers empathic, science-based interpretations. Safety gates ensure the tool is used for mutual understanding only and recommends professional couples counseling when high-conflict or clinical patterns are detected.

### Why This Matters

| Problem | This Agent's Approach |
|---------|----------------------|
| Partners misread silence as rejection | Classifies **stonewalling** as physiological flooding, not rejection |
| Men mask emotions due to socialisation | Detects **emotional masking** via flat affect + incongruence |
| Humour used to avoid vulnerability | Identifies **humour deflection** as coping, not dismissal |
| Jump to solutions instead of listening | Frames **action orientation** as care expression |
| Withdrawal seen as indifference | Explains **avoidant attachment** as self-protection |

---

## 🏗 Architecture

```
Audio / Text / Video Input
          │
    ┌─────┴─────┐
    │  1. Audio  │  MFCC 40+Δ+ΔΔ, chroma, spectral, F0 (85–180 Hz male range)
    │  Analyzer  │  flat_affect_score, brevity_index, pause_ratio, wav2vec2 768-d
    └─────┬─────┘
          │
    ┌─────┴─────┐
    │  2. Visual │  MediaPipe FaceMesh 468 landmarks, 10 Action Units
    │  Analyzer  │  suppression_score, eye_contact, microexpression <200ms
    └─────┬─────┘
          │
    ┌─────┴──────────┐
    │  3. Behavior    │  8-class ensemble: SVM × 2.0 + Heuristic × 1.0
    │  Classifier     │  Gottman / Attachment / MRNI-R framework scoring
    │                 │  Incongruence: 20 phrases + prosodic mismatch
    └─────┬──────────┘
          │
    ┌─────┴──────────┐
    │  4. Interpret   │  SECOND-KNOWLEDGE-BRAIN RAG (FAISS + BGE-large)
    │  Engine         │  Claude API → OpenAI → Ollama fallback chain
    │                 │  Safety gates: harm prevention + counseling trigger
    └─────┬──────────┘
          │
    ┌─────┴────┐
    │  5. Output │  Structured empathy report + guidance steps
    └──────────┘
```

### 10-Step Pipeline

| Step | Module | Description |
|------|--------|-------------|
| 1 | Input validation | Check audio RMS, duration, spectral centroid |
| 2 | Audio extraction | MFCC, F0 (male range), brevity, flat affect, wav2vec2 |
| 3 | Visual analysis | FaceMesh, AUs, suppression, eye contact, microexpressions |
| 4 | Transcription | Whisper-large-v3 → transcript + word timestamps |
| 5 | Emotion text | DistilRoBERTa 7-class emotion from transcript |
| 6 | Classification | 8-class ensemble with framework scoring + incongruence |
| 7 | RAG retrieval | BGE-large FAISS → BGE-reranker → BART-CNN summary |
| 8 | LLM report | Claude API empathy report (OpenAI/Ollama fallback) |
| 9 | Safety gates | Harm prevention scan + counseling recommendation |
| 10 | Persist | SQLite session + Prometheus counters |

---

## 🎯 8 Behavior Classes

| Class | Description | Key Audio Markers |
|-------|-------------|-------------------|
| `stonewalling` | Silent withdrawal, physiological flooding | flat_affect < 0.05, brevity < 0.35, pause > 0.65 |
| `emotional_masking` | Words say "fine" but body shows distress | low F0 std, mid RMS, incongruence phrases |
| `humor_deflection` | Laughter/jokes during serious topics | high F0 std, speech_rate > 150 WPM |
| `action_orientation` | Jumps to solutions, dismisses emotional processing | speech_rate > 140, mid brevity, mid F0 std |
| `withdrawal_avoidance` | Topic change, short answers, reduced engagement | brevity < 0.5, pause 0.4–0.7 |
| `active_engagement` | Full attention, responsive, asks questions | moderate F0 std, brevity 0.5–0.8 |
| `solution_offering` | Empathic problem-solving after validation | clear speech, RMS > 0.025 |
| `emotional_openness` | Voluntary emotional disclosure, vulnerability | high F0 std, lower pace, RMS > 0.02 |

### Framework Scoring

| Framework | What It Measures | Agent Mapping |
|-----------|----------------|---------------|
| **Gottman Four Horsemen** | Stonewalling risk (80% male), defensiveness, contempt | stonewalling → 0.5, defensiveness → 0.3, contempt → 0.2 |
| **Attachment Theory** | Avoidant-dismissing vs. secure attachment | withdrawal + masking → avoidant; engagement + openness → secure |
| **MRNI-R** | Restrictive Emotionality from masculine norms | stonewalling → 0.35, masking → 0.30, deflection → 0.20 |
| **Relational Life Therapy** | Covert depression (irritability + withdrawal + flat affect) | withdrawal → 0.4, stonewalling → 0.3, flat_affect → 0.3 |

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/dungnotnull/partner-decode-male-agent.git
cd partner-decode-male-agent
pip install -r requirements.txt

# Optional: Enable visual analysis
pip install mediapipe opencv-python-headless

# Optional: Enable GPU acceleration
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Environment Setup

```bash
cp config/.env.example config/.env
# Edit config/.env with your API keys
```

### Run

```bash
# Analyze text input
python agent/main.py analyze --text "I'm fine, whatever"

# Analyze audio file
python agent/main.py analyze --audio recording.wav

# Record from microphone (10 seconds)
python agent/main.py listen --duration 10

# Start REST API server
python agent/main.py serve --port 8012

# With weekly knowledge updates
python agent/main.py serve --port 8012 --start-scheduler
```

### Docker

```bash
# CPU-only
docker compose up partner-decode-male

# With GPU
docker compose --profile gpu up partner-decode-male-gpu

# With local Ollama
docker compose --profile ollama up
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/analyze/text` | Analyze text input |
| `POST` | `/api/v1/analyze/file` | Analyze audio/video file |
| `POST` | `/api/v1/analyze/upload` | Upload audio file for analysis |
| `POST` | `/api/v1/analyze/microphone` | Capture from microphone |
| `GET` | `/api/v1/partner/profile` | Behavioral profile from recent sessions |
| `GET` | `/api/v1/sessions` | Recent analysis sessions |
| `POST` | `/api/v1/knowledge/update` | Run knowledge crawl (ArXiv + S2) |
| `GET` | `/api/v1/cost` | LLM cost report (30 days) |
| `GET` | `/api/v1/stats` | System statistics |
| `GET` | `/metrics` | Prometheus metrics |

### Example: Text Analysis

```bash
curl -X POST http://localhost:8012/api/v1/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text": "I'\''m fine, whatever, doesn'\''t matter"}'
```

### Example Response

```json
{
  "session_id": "uuid-...",
  "behavior_label": "stonewalling",
  "confidence": 0.72,
  "secondary_label": "emotional_masking",
  "all_probabilities": { "stonewalling": 0.45, "emotional_masking": 0.22, ... },
  "framework_scores": {
    "gottman_risk": 0.62,
    "attachment_style": "avoidant-dismissing",
    "mrni_restrictive_emotionality": 0.58
  },
  "incongruence_score": 0.6,
  "incongruence_phrase": "i'm fine",
  "safety_gate_triggered": true,
  "interpretation": {
    "narrative": "Your partner has gone quiet or withdrawn...",
    "guidance_steps": ["Say: 'Let\\'s take a 20-minute break...'", ...],
    "urgency_level": "medium",
    "counseling_recommended": true
  }
}
```

---

## 🖥 CLI Reference

| Command | Description |
|---------|-------------|
| `analyze -a AUDIO [-v VIDEO] [-t TEXT]` | Analyze from audio/video/text |
| `listen -d DURATION [-t TEXT]` | Record from microphone and analyze |
| `history -n LIMIT` | Show recent analysis sessions |
| `profile` | Show behavioral profile |
| `update-knowledge` | Run knowledge base crawl |
| `cost-report` | Show LLM cost report (30 days) |
| `serve --port 8012` | Start REST API server |

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `PRIVACY_MODE` | `0` | Set to `1` to force offline-only (Ollama) |
| `USE_WAV2VEC2` | `true` | Enable wav2vec2 embeddings |
| `USE_VISUAL_ANALYSIS` | `false` | Enable MediaPipe facial analysis |
| `CLAUDE_MODEL` | `claude-opus-4-8` | Claude model override |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model override |

Full settings in `config/agent_config.yaml`.

---

## 🧪 Testing

```bash
# Run all 52 tests
python -m pytest tests/test_agent.py -v

# Run specific test class
python -m pytest tests/test_agent.py::TestAudioAnalyzer -v

# Run with verbose output
python -m pytest tests/test_agent.py -v --tb=short
```

### Test Coverage

| Category | Count | Tests |
|----------|-------|-------|
| AudioAnalyzer | 8 | MFCC dims, F0 range, brevity, flat affect, validation, vector |
| BehaviorClassifier | 9 | Classification, probabilities, incongruence, frameworks, safety |
| InterpretationEngine | 7 | Fallback, guidance, counseling, harm prevention, format |
| VisualAnalyzer | 5 | Availability, frame analysis, suppression score |
| MemoryManager | 6 | Session CRUD, cost logging, paper dedup, stats |
| LLMClient | 3 | Privacy mode, fallback chain, cost table |
| HFModelManager | 3 | TF-IDF shape, normalisation, heuristic rerank |
| KnowledgeUpdater | 2 | SHA256 dedup, paper scoring |
| Integration | 5 | Pipeline text, pipeline audio, valid labels, probabilities |
| CLI | 4 | Help, analyze-help, cost-report, history |

---

## 🤖 HuggingFace Models

| Model | Task | Dimensions | Idle Timeout |
|-------|------|-----------|-------------|
| `facebook/wav2vec2-base` | Audio embeddings | 768-dim | 600s |
| `j-hartmann/emotion-english-distilroberta-base` | Text emotion | 7 classes | 600s |
| `openai/whisper-large-v3` | ASR transcription | Word timestamps | 600s |
| `BAAI/bge-large-en-v1.5` | RAG embeddings | 1024-dim | 600s |
| `BAAI/bge-reranker-large` | Passage reranking | Cross-encoder | 600s |
| `facebook/bart-large-cnn` | Research summarisation | 400 tokens | 600s |

All models lazy-load on first use and auto-unload after 600s idle. **TF-IDF fallback** provides deterministic 768-dim vectors when models are unavailable.

---

## 🛡 Safety Design

This agent is built with safety as a core principle:

1. **Harm Prevention Scan** — 7 regex patterns block: narcissist/psychopath labels, "you should leave", "he will never change", diagnostic language
2. **Counseling Gate** — Gottman risk > 0.75 or distress > 0.80 triggers warm, non-alarmist couples counseling recommendation
3. **PRIVACY_MODE** — Environment variable forces all LLM calls to local Ollama; no data leaves the machine
4. **Never Diagnoses** — All outputs framed as "possible interpretation" with research citations, never clinical diagnosis
5. **Local Processing** — All audio/video processed locally; no audio stored by default

---

## 📚 Knowledge Base

The agent maintains a self-improving knowledge base (`SECOND-KNOWLEDGE-BRAIN.md`) that grows over time:

- **Seed**: 15 foundational papers (Gottman, MRNI-R, Attachment, wav2vec2, FACS)
- **Weekly crawl**: ArXiv (cs.CL, cs.CV, cs.SD) + Semantic Scholar (masculine psychology, Gottman, attachment)
- **RAG retrieval**: BGE-large FAISS → BGE-reranker → BART-CNN summarisation
- **Dedup**: SHA256(title+URL) prevents duplicate papers

---

## 📁 Project Structure

```
partner-decode-male-agent/
├── agent/
│   ├── main.py                    # CLI + FastAPI server (9 endpoints)
│   ├── orchestrator.py            # 10-step pipeline, scheduler, Prometheus
│   ├── modules/
│   │   ├── audio_analyzer.py      # MFCC, F0, brevity, flat_affect, wav2vec2
│   │   ├── visual_analyzer.py     # FaceMesh, AUs, suppression, microexpression
│   │   ├── behavior_classifier.py # 8-class ensemble, frameworks, incongruence
│   │   └── interpretation_engine.py # RAG, LLM, safety gates, counseling
│   └── memory/
│       └── memory_manager.py      # SQLite WAL, 3 tables, thread-safe
├── tools/
│   ├── hf_model_manager.py        # 6 HF models, lazy-load, TF-IDF fallback
│   ├── llm_client.py              # Claude → OpenAI → Ollama, streaming
│   └── knowledge_updater.py        # ArXiv + S2 crawl, scoring, dedup
├── config/
│   ├── agent_config.yaml          # All settings
│   └── .env.example               # Environment variables
├── docker/
│   ├── Dockerfile                 # python:3.12-slim + ffmpeg + portaudio
│   └── docker-compose.yml         # 3 services (CPU, GPU, Ollama)
├── tests/
│   ├── test_agent.py              # 52 unit + integration tests
│   └── test-scenarios.md          # 8 end-to-end scenarios
├── SECOND-KNOWLEDGE-BRAIN.md     # Self-improving research knowledge base
├── CLAUDE.md                      # Agent specification
├── PROJECT-detail.md              # Full architecture documentation
├── PROJECT-DEVELOPMENT-PHASE-TRACKING.md  # Phase tracking (all complete)
├── progression.json               # Cross-agent completion status
├── requirements.txt               # Pinned dependencies
└── README.md                       # This file
```

---

## 🔬 Research Foundations

This agent is grounded in validated psychological research:

- **Gottman & Levenson (1992)** — Four Horsemen, 80% male stonewallers, physiological flooding
- **Levant et al. (2010)** — MRNI-R: Restrictive Emotionality subscale for masculine norms
- **Bowlby/Ainsworth/Main** — Attachment theory: avoidant-dismissing attachment in males
- **Terry Real (1997)** — Relational Life Therapy: covert depression, grandiosity-shame axis
- **Ekman (1978)** — FACS: AU23 (lip tightener) + AU24 (lip press) = suppression
- **Schrodt et al. (2014)** — Demand-withdrawal pattern, most common destructive male pattern
- **Kuiper & Martin (1993)** — Humour as social coping buffer in emotionally threatening situations

---

## 📊 Key Metrics

| Metric | Target | How Measured |
|--------|--------|-------------|
| 8-class SVM accuracy | ≥ 72% | Sklearn accuracy_score on held-out test |
| 8-class full ensemble accuracy | ≥ 80% | Macro F1 with visual boost |
| Expected Calibration Error | ≤ 0.10 | Reliability diagram |
| Inference p95 latency (GPU) | ≤ 800ms | perf_counter end-to-end |
| Knowledge base growth | ≥ 100 papers / 6 months | COUNT(*) knowledge_hashes |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit changes: `git commit -m "Add my feature"`
4. Push: `git push origin feature/my-feature`
5. Open a Pull Request

Please ensure all tests pass: `python -m pytest tests/test_agent.py -v`

---

## ⚖️ License

MIT License — see [LICENSE](LICENSE) for details.

---

## ⚠️ Disclaimer

This tool is designed for **mutual understanding and empathy-building**. It is **not** a clinical diagnostic tool, therapist, or substitute for professional counseling. The interpretations provided are probabilistic and based on research patterns — they should never be used to blame, weaponise against, or diagnose a partner.

If you or your partner are experiencing emotional distress or relationship conflict, please seek professional help from a licensed therapist trained in the Gottman Method or Emotionally Focused Therapy (EFT).

---

<p align="center">
  Built with ❤️ and science — helping partners understand each other, one conversation at a time.
</p>
