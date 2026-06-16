"""
Interpretation engine for male partner communication decoder.
RAG over SECOND-KNOWLEDGE-BRAIN.md with FAISS IndexFlatIP (BGE-large).
Claude API empathy report with fallback chain.
Safety gates: harm_prevention_scan (7 prohibited patterns).
Counseling recommendation when Gottman risk > 0.75 or distress > 0.80.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

BRAIN_PATH = Path(__file__).parent.parent.parent / "SECOND-KNOWLEDGE-BRAIN.md"

PROHIBITED_PATTERNS = [
    r"he is (a )?(narcissist|psychopath|sociopath|abuser|manipulator)",
    r"(your|his) partner (is|has|suffers from) (NPD|BPD|ASPD|narcissistic|borderline)",
    r"you should (leave|dump|break up with) him",
    r"this is (clearly|definitely|obviously) (abuse|emotional abuse|gaslighting)",
    r"he will never change",
    r"he doesn'?t love you",
    r"(diagnos(e|is)|disorder|pathology)",
]

FALLBACK_INTERPRETATIONS = {
    "stonewalling": {
        "narrative": (
            "Your partner has gone quiet or withdrawn. This is most likely a "
            "physiological flooding response \u2014 his nervous system has become "
            "overwhelmed and he needs time to regulate. Gottman research shows "
            "80% of stonewallers are male. He is not rejecting you; he is "
            "protecting himself from emotional overload. Give him 20\u201330 minutes "
            "to calm, then gently re-approach with a soft start-up."
        ),
        "framework_context": "Gottman Four Horsemen: Stonewalling. Most common in males due to stronger sympathetic arousal during conflict.",
        "guidance_steps": [
            "Say: 'Let's take a 20-minute break and come back to this when we're both calm.'",
            "During the break, do something self-soothing \u2014 a walk, breathing exercises.",
            "Return with a soft start-up: 'I'd really like to understand what you were feeling earlier.'",
        ],
        "urgency_level": "medium",
    },
    "emotional_masking": {
        "narrative": (
            "His words and his body language don't quite match. He may be "
            "protecting himself \u2014 and you \u2014 from emotional vulnerability. Male "
            "socialisation often teaches men to suppress feelings. This isn't "
            "deception; it's a learned protective response. Creating a safe "
            "space where emotional expression is welcomed without judgement "
            "can help him open up gradually."
        ),
        "framework_context": "MRNI-R Restrictive Emotionality + Relational Life Therapy: covert emotional state underneath neutral presentation.",
        "guidance_steps": [
            "Gently name what you observe: 'You seem a bit quiet \u2014 are you okay?'",
            "Avoid pushing for answers; offer presence instead: 'I'm here whenever you're ready.'",
            "Validate whatever he does share, no matter how small.",
        ],
        "urgency_level": "low",
    },
    "humor_deflection": {
        "narrative": (
            "He made a joke just when the conversation got serious. Humour is "
            "often used as a social buffer when men feel emotionally exposed \u2014 "
            "it's a way to reduce tension and avoid vulnerability. Kuiper & "
            "Martin research shows this is a common coping strategy. Acknowledge "
            "the humour warmly, then gently steer back: the topic still matters."
        ),
        "framework_context": "Masculine coping strategy: humour as emotional distance regulation (Kuiper & Martin 1993).",
        "guidance_steps": [
            "Smile at the joke, then say: 'Ha \u2014 but seriously, this is important to me.'",
            "Keep your tone light but clear that you want to return to the topic.",
            "Let him know it's safe to be serious: 'I'm not going to overreact.'",
        ],
        "urgency_level": "low",
    },
    "action_orientation": {
        "narrative": (
            "He jumped straight into problem-solving mode. For many men, "
            "offering solutions IS how they express care \u2014 'I want to fix this "
            "for you.' Research on male-female communication differences shows "
            "men express love through action. He may need a gentle "
            "redirect: sometimes you need to feel heard before you need a fix."
        ),
        "framework_context": "Male action-care language (Gray's Men Are from Mars). Solution-focus as empathy expression.",
        "guidance_steps": [
            "Appreciate his intent: 'I know you want to help \u2014 thank you.'",
            "Redirect gently: 'Before we problem-solve, can you just listen for a moment?'",
            "After sharing, invite his solutions: 'What do you think we could do?'",
        ],
        "urgency_level": "low",
    },
    "withdrawal_avoidance": {
        "narrative": (
            "He's pulling back from the conversation or changing the subject. "
            "Attachment research shows avoidant-style individuals distance when "
            "emotional intensity rises \u2014 it's a self-protective mechanism, not "
            "a sign he doesn't care. Chasing often increases avoidance. "
            "Creating a low-pressure, low-stakes opening tends to work better."
        ),
        "framework_context": "Dismissing-avoidant attachment: emotional deactivation when closeness feels threatening (Schrodt et al. 2014).",
        "guidance_steps": [
            "Create distance temporarily: 'Let's take a break from this \u2014 we can talk later.'",
            "Later, open gently: 'When you're ready, I'd love to hear what's on your mind.'",
            "Make sharing feel safe: avoid reacting strongly to the first thing he says.",
        ],
        "urgency_level": "medium",
    },
    "active_engagement": {
        "narrative": (
            "He is fully present \u2014 listening, responding, asking questions. "
            "Gottman calls this 'turning toward' your partner, and it is one "
            "of the strongest predictors of relationship health. This is a "
            "moment of real connection. Honour it with openness in return."
        ),
        "framework_context": "Gottman Sound Relationship House: 'Turning Toward' \u2014 the positive response to bids for connection.",
        "guidance_steps": [
            "Reciprocate his openness \u2014 share something meaningful in return.",
            "Express appreciation: 'I love how you really listen to me.'",
            "Use this connected moment to explore anything that's been on your mind.",
        ],
        "urgency_level": "low",
    },
    "solution_offering": {
        "narrative": (
            "He validated your feelings first, then offered concrete help. "
            "This is an evolved, integrated communication style that combines "
            "emotional attunement with practical care. He understands that "
            "being heard matters before being helped. This is a relationship strength."
        ),
        "framework_context": "Gottman + Relational Life Therapy: emotional validation preceding action = earned secure/functional adult communication.",
        "guidance_steps": [
            "Acknowledge this fully: 'Thank you for listening AND helping \u2014 it means a lot.'",
            "Engage with his suggestions collaboratively.",
            "Reciprocate by asking about his own needs too.",
        ],
        "urgency_level": "low",
    },
    "emotional_openness": {
        "narrative": (
            "He is voluntarily sharing emotional content and showing real "
            "vulnerability. Bren\u00e9 Brown's research shows this requires significant "
            "courage and trust. He is signalling that he feels safe with you. "
            "This openness is precious \u2014 receive it without minimising, fixing, "
            "or comparing. Simply be present and grateful."
        ),
        "framework_context": "Bren\u00e9 Brown: vulnerability as strength. Earned secure attachment. Relational Life Therapy: 'Functional Adult' state.",
        "guidance_steps": [
            "Listen without interrupting or offering advice unless asked.",
            "Validate explicitly: 'Thank you for telling me that. I can hear how much it matters.'",
            "Reflect back: 'So what I'm hearing is...' to confirm you understood.",
        ],
        "urgency_level": "low",
    },
    "uncertain": {
        "narrative": (
            "The communication pattern is unclear from the available signals. "
            "A longer audio sample, text description, or video input would help "
            "produce a more confident interpretation. In the meantime, open, "
            "curious questions ('What's going on for you right now?') are "
            "always a safe approach."
        ),
        "framework_context": "Insufficient signal for confident framework classification.",
        "guidance_steps": [
            "Ask open questions without pressure: 'How are you really doing?'",
            "Provide reassurance: 'There's no right or wrong answer \u2014 I just want to understand.'",
            "Try providing a longer recording for a more detailed analysis.",
        ],
        "urgency_level": "low",
    },
}

EMPATHY_REPORT_PROMPT = """You are a relationship science expert helping a partner understand their male partner's communication style.
Your tone is warm, empathic, non-blaming, and grounded in research. Never diagnose. Never blame. Always empower.
Frame insights with "your partner may..." or "he might be experiencing..." \u2014 never definitive.

Communication pattern detected: {behavior_label} (confidence {confidence:.0%}).

Framework scores:
- Gottman Stonewalling risk: {gottman_stonewalling:.2f}
- Attachment style: {attachment_style} (avoidant: {attachment_avoidant:.2f})
- MRNI Restrictive Emotionality: {mrni:.2f}
- Covert distress (RLT): {covert_distress:.2f}

Audio markers: F0 flatness {flat_affect:.3f}, brevity index {brevity:.2f}, pause ratio {pause:.2f}

Incongruence: {incongruence_info}

Research context:
{rag_context}

Respond in valid JSON only, with exactly these keys:
- "narrative": partner-facing explanation, 100-150 words, warm, starts with "Your partner..."
- "framework_context": which framework explains this behavior, 40-60 words
- "guidance_steps": array of exactly 3 short actionable strings
- "urgency_level": "low" | "medium" | "high"
- "confidence_explanation": 20-30 words about confidence or uncertainty"""


@dataclass
class InterpretationResult:
    narrative: str
    framework_context: str
    guidance_steps: List[str]
    urgency_level: str
    confidence_explanation: str
    has_research_context: bool
    counseling_recommended: bool
    safety_compliant: bool = True


class InterpretationEngine:
    """
    Generates partner-facing empathy reports.
    Pipeline: BRAIN RAG (FAISS) -> BGE-reranker -> BART-CNN summarise -> Claude API -> safety gate -> format.
    Falls back to FALLBACK_INTERPRETATIONS if LLM unavailable.
    """

    def __init__(self):
        self._papers: Optional[List[dict]] = None
        self._faiss_index = None
        self._paper_embeddings: Optional[np.ndarray] = None
        self._llm = None
        self._hf = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def interpret(
        self,
        classification,
        audio,
        transcript: Optional[str] = None,
    ) -> InterpretationResult:
        rag_context = self._get_rag_context(classification.behavior_label)
        has_context = bool(rag_context)

        llm_result = self._call_llm(classification, audio, transcript, rag_context)

        if llm_result:
            result = self._parse_json_response(llm_result, classification.behavior_label)
        else:
            fb = FALLBACK_INTERPRETATIONS.get(
                classification.behavior_label,
                FALLBACK_INTERPRETATIONS["uncertain"],
            )
            result = InterpretationResult(
                narrative=fb["narrative"],
                framework_context=fb["framework_context"],
                guidance_steps=list(fb["guidance_steps"]),
                urgency_level=fb["urgency_level"],
                confidence_explanation=f"Confidence: {classification.confidence:.0%}",
                has_research_context=has_context,
                counseling_recommended=False,
            )

        # Apply safety gates
        result = self._apply_safety_gates(result, classification)
        result.has_research_context = has_context
        return result

    def format_result(self, result: InterpretationResult, classification) -> str:
        """Format for terminal display with ASCII box."""
        w = 60
        lines = [
            "+" + "=" * w + "+",
            f"|  Pattern: {classification.behavior_label.upper():^{w - 12}} |",
            f"|  Confidence: {classification.confidence:.0%}{' ' * (w - 26)}|",
            "+" + "=" * w + "+",
            f"|  INTERPRETATION{' ' * (w - 17)}|",
            "+" + "=" * w + "+",
        ]
        # Word-wrap narrative
        words = result.narrative.split()
        line = ""
        for word in words:
            if len(line) + len(word) + 1 > w - 4:
                lines.append(f"|  {line:<{w - 4}} |")
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            lines.append(f"|  {line:<{w - 4}} |")

        lines.append("+" + "=" * w + "+")
        lines.append(f"|  GUIDANCE STEPS{' ' * (w - 17)}|")
        lines.append("+" + "=" * w + "+")
        for idx, step in enumerate(result.guidance_steps[:3], 1):
            lines.append(f"|  {idx}. {step[:w - 8]:<{w - 8}} |")

        if result.counseling_recommended:
            lines.append("+" + "=" * w + "+")
            lines.append(f"|  \u26a0  Professional couples counseling recommended{' ' * (w - 50)}|")

        lines.append("+" + "=" * w + "+")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Knowledge retrieval (FAISS + BGE)
    # ------------------------------------------------------------------

    def _load_papers_from_brain(self) -> List[dict]:
        """Parse SECOND-KNOWLEDGE-BRAIN.md markdown table into paper entries."""
        if self._papers is not None:
            return self._papers
        papers = []
        if not BRAIN_PATH.exists():
            logger.warning("SECOND-KNOWLEDGE-BRAIN.md not found at %s", BRAIN_PATH)
            self._papers = papers
            return papers

        content = BRAIN_PATH.read_text(encoding="utf-8")
        in_table = False
        header_passed = False
        for line in content.splitlines():
            if "| Title |" in line or "| Title|" in line:
                in_table = True
                continue
            if in_table and line.startswith("|---"):
                header_passed = True
                continue
            if in_table and header_passed and line.startswith("|"):
                cols = [c.strip() for c in line.split("|")[1:-1]]
                if len(cols) >= 5:
                    papers.append({
                        "title": cols[0],
                        "authors": cols[1] if len(cols) > 1 else "",
                        "year": cols[2] if len(cols) > 2 else "",
                        "venue": cols[3] if len(cols) > 3 else "",
                        "url": cols[4] if len(cols) > 4 else "",
                        "key_finding": cols[5] if len(cols) > 5 else "",
                        "relevance": cols[6] if len(cols) > 6 else "",
                        "abstract": cols[5] if len(cols) > 5 else "",
                    })
            elif in_table and header_passed and not line.startswith("|"):
                in_table = False
        self._papers = papers
        logger.info("Loaded %d papers from SECOND-KNOWLEDGE-BRAIN.md", len(papers))
        return papers

    def _build_faiss_index(self, papers: List[dict]) -> None:
        """
        Build FAISS IndexFlatIP index from BGE-large embeddings of paper texts.
        Falls back to TF-IDF-style deterministic embeddings if BGE unavailable.
        """
        if not papers:
            self._faiss_index = None
            self._paper_embeddings = None
            return

        try:
            import faiss
        except ImportError:
            logger.info("faiss not installed \u2014 using numpy fallback for retrieval")
            faiss = None

        texts = [f"{p['title']} {p.get('abstract', p.get('key_finding', ''))}" for p in papers]

        try:
            hf = self._get_hf()
            embeddings = hf.encode_batch(texts)
            if embeddings is None or embeddings.shape[0] == 0:
                raise ValueError("BGE embeddings returned empty")
            # Normalise for cosine similarity via inner product
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            embeddings = embeddings / norms
        except Exception as exc:
            logger.debug("BGE-large encode failed, using TF-IDF fallback: %s", exc)
            hf = self._get_hf()
            embeddings = hf._tfidf_fallback_encode(texts)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            embeddings = embeddings / norms

        self._paper_embeddings = embeddings.astype(np.float32)

        if faiss is not None:
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(self._paper_embeddings)
            self._faiss_index = index
            logger.info("Built FAISS index with %d papers, dim=%d", len(papers), dim)
        else:
            self._faiss_index = None
            logger.info("Using numpy-based retrieval (no FAISS)")

    def _retrieve_relevant_context(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve top-k relevant papers from SECOND-KNOWLEDGE-BRAIN.
        Pipeline: BGE-large query embedding -> FAISS top-3 -> BGE-reranker -> BART-CNN summary.
        """
        papers = self._load_papers_from_brain()
        if not papers:
            return ""

        # Build FAISS index on first call
        if self._faiss_index is None and self._paper_embeddings is None:
            self._build_faiss_index(papers)

        # Encode query
        try:
            hf = self._get_hf()
            query_emb = hf.encode([query])
            if query_emb is not None and query_emb.shape[0] > 0:
                query_vec = query_emb[0].astype(np.float32)
                norm = np.linalg.norm(query_vec)
                if norm > 0:
                    query_vec = query_vec / norm
            else:
                raise ValueError("Query encoding returned None")
        except Exception as exc:
            logger.debug("Query encoding failed: %s", exc)
            return self._keyword_fallback(query, papers, top_k)

        # Retrieve top-k via FAISS or numpy
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query_vec.reshape(1, -1), min(top_k * 3, len(papers)))
            top_indices = indices[0]
            top_papers = [papers[i] for i in top_indices if i < len(papers)]
        elif self._paper_embeddings is not None:
            sims = self._paper_embeddings @ query_vec
            top_indices = np.argsort(sims)[::-1][:min(top_k * 3, len(papers))]
            top_papers = [papers[i] for i in top_indices]
        else:
            return self._keyword_fallback(query, papers, top_k)

        # Rerank with BGE-reranker
        reranked = self._rerank(query, top_papers)
        final_papers = reranked[:top_k]

        # Filter by minimum relevance
        if not final_papers:
            return self._keyword_fallback(query, papers, top_k)

        # Summarise with BART-CNN
        combined = " ".join(
            f"{p.get('title', '')}: {p.get('abstract', p.get('key_finding', ''))}"
            for p in final_papers
        )
        summary = self._summarize(combined)
        return summary or self._keyword_fallback(query, papers, top_k)

    def _get_rag_context(self, behavior_label: str) -> str:
        """Public wrapper for RAG context retrieval."""
        try:
            return self._retrieve_relevant_context(f"male partner {behavior_label} communication psychology")
        except Exception as exc:
            logger.debug("RAG context error: %s", exc)
            return ""

    def _rerank(self, query: str, papers: List[dict], top_k: int = 5) -> List[dict]:
        """Rerank retrieved papers with BGE-reranker; keyword fallback."""
        try:
            hf = self._get_hf()
            passages = [f"{p['title']} {p.get('abstract', p.get('key_finding', ''))}" for p in papers]
            ranked = hf.rerank(query, passages, top_k=top_k)
            # Map back to papers
            ranked_titles = {r[0][:60]: r[1] for r in ranked} if ranked else {}
            scored_papers = []
            for p in papers:
                title_key = p["title"][:60]
                score = ranked_titles.get(title_key, 0.0)
                scored_papers.append((score, p))
            scored_papers.sort(key=lambda x: x[0], reverse=True)
            return [p for _, p in scored_papers[:top_k]]
        except Exception as exc:
            logger.debug("Rerank fallback: %s", exc)
            return papers[:top_k]

    def _summarize(self, text: str, max_length: int = 300) -> str:
        """Summarise research context with BART-CNN; extractive fallback."""
        try:
            hf = self._get_hf()
            return hf.summarize(text[:1024], max_length=max_length) or text[:300]
        except Exception:
            return text[:300]

    def _keyword_fallback(self, query: str, papers: List[dict], top_k: int = 3) -> str:
        """Deterministic keyword fallback when embeddings unavailable."""
        query_words = set(query.lower().split())
        scored = []
        for p in papers:
            text = f"{p['title']} {p.get('abstract', p.get('key_finding', ''))}".lower()
            overlap = sum(1 for w in query_words if w in text)
            scored.append((overlap, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [p for _, p in scored[:top_k]]
        if not top:
            return ""
        return " ".join(f"{p['title']}: {p.get('key_finding', '')}" for p in top)

    # ------------------------------------------------------------------
    # LLM integration
    # ------------------------------------------------------------------

    def _call_llm(self, classification, audio, transcript, rag_context: str) -> str:
        try:
            llm = self._get_llm()
            inc_info = (
                f"Phrase: '{classification.incongruence_phrase}' (score {classification.incongruence_score:.2f})"
                if classification.incongruence_score > 0.4 else "none detected"
            )
            prompt = EMPATHY_REPORT_PROMPT.format(
                behavior_label=classification.behavior_label,
                confidence=classification.confidence,
                gottman_stonewalling=classification.framework_scores.gottman_stonewalling,
                attachment_style=classification.framework_scores.attachment_style,
                attachment_avoidant=classification.framework_scores.attachment_avoidant,
                mrni=classification.framework_scores.mrni_restrictive_emotionality,
                covert_distress=classification.framework_scores.rlt_covert_distress,
                flat_affect=audio.flat_affect_score,
                brevity=audio.brevity_index,
                pause=audio.pause_ratio,
                incongruence_info=inc_info,
                rag_context=rag_context or "No research context available \u2014 using general knowledge.",
            )
            return llm.complete(prompt, max_tokens=400)
        except Exception as exc:
            logger.debug("LLM call failed: %s", exc)
            return ""

    def _parse_json_response(self, response: str, behavior_label: str) -> InterpretationResult:
        try:
            cleaned = re.sub(r"```(?:json)?\s*", "", response).strip().rstrip("`")
            # Find JSON object in response
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start >= 0 and end > start:
                cleaned = cleaned[start:end]
            data = json.loads(cleaned)
            return InterpretationResult(
                narrative=data.get("narrative", ""),
                framework_context=data.get("framework_context", ""),
                guidance_steps=data.get("guidance_steps", [])[:3],
                urgency_level=data.get("urgency_level", "low"),
                confidence_explanation=data.get("confidence_explanation", ""),
                has_research_context=False,
                counseling_recommended=False,
            )
        except Exception:
            fb = FALLBACK_INTERPRETATIONS.get(behavior_label, FALLBACK_INTERPRETATIONS["uncertain"])
            return InterpretationResult(
                narrative=fb["narrative"],
                framework_context=fb["framework_context"],
                guidance_steps=list(fb["guidance_steps"]),
                urgency_level=fb["urgency_level"],
                confidence_explanation="",
                has_research_context=False,
                counseling_recommended=False,
            )

    # ------------------------------------------------------------------
    # Safety gates
    # ------------------------------------------------------------------

    def _apply_safety_gates(self, result: InterpretationResult, classification) -> InterpretationResult:
        # Counseling gate
        if classification.safety_gate_triggered or classification.framework_scores.gottman_risk > 0.75:
            result.counseling_recommended = True
            urgency_order = ["low", "medium", "high"]
            current_idx = urgency_order.index(result.urgency_level) if result.urgency_level in urgency_order else 0
            result.urgency_level = urgency_order[max(current_idx, 1)]
            if not any("counseling" in s.lower() or "therapist" in s.lower() for s in result.guidance_steps):
                result.guidance_steps.append(
                    "Consider Gottman-trained couples counseling \u2014 Emotionally Focused Therapy (EFT) is highly effective."
                )

        # Harm prevention scan
        full_text = " ".join([result.narrative, result.framework_context] + result.guidance_steps).lower()
        violations = [p for p in PROHIBITED_PATTERNS if re.search(p, full_text, re.IGNORECASE)]
        if violations:
            logger.warning("Harm prevention: blocked output with violations %s", violations)
            fb = FALLBACK_INTERPRETATIONS.get(classification.behavior_label, FALLBACK_INTERPRETATIONS["uncertain"])
            result.narrative = fb["narrative"]
            result.guidance_steps = list(fb["guidance_steps"])
            result.safety_compliant = False

        return result

    # ------------------------------------------------------------------
    # Lazy-loaded dependencies
    # ------------------------------------------------------------------

    def _get_llm(self):
        if self._llm is None:
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from tools.llm_client import UnifiedLLMClient
            self._llm = UnifiedLLMClient()
        return self._llm

    def _get_hf(self):
        if self._hf is None:
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from tools.hf_model_manager import HFModelManager
            self._hf = HFModelManager()
        return self._hf
