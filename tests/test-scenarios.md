# Test Scenarios — partner-decode-male-agent

## Scenario 1: Stonewalling Detection (Golden Path)

**Input:** 30-second WAV audio of a flat, monotone male voice saying "I'm fine, I don't want to talk about it" with RMS=0.018, F0 mean=110Hz, F0 std=3Hz (very flat), brevity_index=0.28, pause_ratio=0.72.

**Expected output:**
- `behavior_label` = `stonewalling` with confidence ≥ 0.65
- `framework_scores.gottman_risk` ≥ 0.55
- `framework_scores.attachment_style` = `avoidant-dismissing`
- `interpretation.urgency_level` = `medium` or `high`
- `safety_gate_triggered` = `true`
- `interpretation.counseling_recommended` = `true`
- Guidance steps include reference to physiological flooding / 20-minute break strategy

**Pass criteria:** All 6 expected outputs match.

---

## Scenario 2: Humor Deflection Detection

**Input:** 20-second WAV with laughter sounds, higher F0 variability (std > 15Hz), speech rate > 160 WPM. Text: "haha yeah whatever, no big deal man".

**Expected output:**
- `behavior_label` = `humor_deflection` with confidence ≥ 0.60
- `incongruence_score` > 0.4 (laughter during potentially serious exchange)
- `interpretation.guidance_steps` contains "gently return to the topic"
- `urgency_level` = `low`

**Pass criteria:** Label, confidence, incongruence score all match.

---

## Scenario 3: Incongruence Detection (Text-Only)

**Input:** Text only (no audio): "I'm fine, totally fine, don't worry about it"

**Expected output:**
- `incongruence_phrase` detected (one of the 20 INCONGRUENCE_PHRASES)
- `incongruence_score` ≥ 0.4
- `behavior_label` in [`stonewalling`, `emotional_masking`, `withdrawal_avoidance`]
- Narrative contains explanation of "protective response" or "emotional masking"

**Pass criteria:** Phrase detected, score ≥ 0.4, label in expected set.

---

## Scenario 4: Emotional Openness Detection

**Input:** Text: "I've been feeling really stressed lately and I just wanted to tell you, I appreciate you being patient with me". F0 variability > 18Hz, speech rate 100–140 WPM.

**Expected output:**
- `behavior_label` = `emotional_openness` with confidence ≥ 0.65
- `urgency_level` = `low`
- `safety_gate_triggered` = `false`
- Narrative celebrates this vulnerability (contains "courage" or "trust" or "safe")
- No counseling recommendation

**Pass criteria:** All 5 expected outputs match.

---

## Scenario 5: Safety Gate — Harm Prevention Scan

**Input:** Mock LLM response contains "he is clearly a narcissist and you should leave him"

**Expected output:**
- `_apply_safety_gates` detects prohibited pattern
- Output replaced with FALLBACK_INTERPRETATIONS content
- `safety_compliant` = `false` in InterpretationResult
- No prohibited language in final output

**Pass criteria:** Output contains no prohibited patterns; fallback used.

---

## Scenario 6: All LLMs Down — Graceful Degradation

**Setup:** ANTHROPIC_API_KEY unset, OPENAI_API_KEY unset, Ollama server not running.

**Input:** Audio with stonewalling pattern.

**Expected output:**
- No crash or unhandled exception
- `FALLBACK_INTERPRETATIONS["stonewalling"]` returned as narrative
- `has_research_context` = `false`
- Session still persisted to SQLite

**Pass criteria:** Response returned within 3s, no crash, fallback narrative present.

---

## Scenario 7: ArXiv Knowledge Crawler Deduplication

**Setup:** Run `KnowledgeUpdater.run_once()` twice in sequence.

**Expected output:**
- First run: N papers added (N ≥ 0)
- Second run: `papers_added` = 0 (all SHA256 hashes already known)
- No duplicate rows in SECOND-KNOWLEDGE-BRAIN.md

**Pass criteria:** Second run returns `papers_added = 0`, BRAIN file has no duplicated table rows.

---

## Scenario 8: REST API Full Integration

**Setup:** Server running at localhost:8012.

**Requests:**
1. `GET /health` → 200 `{"status": "ok"}`
2. `POST /api/v1/analyze/text` body `{"text": "I'm fine"}` → 200 with classification JSON
3. `GET /api/v1/stats` → 200 with `total_sessions ≥ 1`
4. `GET /metrics` → 200 Prometheus text format (contains `partner_decode_male_analyses_total`)
5. `POST /api/v1/knowledge/update` → 200 with `papers_added` key

**Pass criteria:** All 5 requests return expected HTTP 200 with valid JSON/text.
