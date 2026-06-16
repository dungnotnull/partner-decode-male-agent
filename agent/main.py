"""
Entry point for partner-decode-male-agent.
CLI (Click) + REST API (FastAPI) on port 8012.
Production-grade: Pydantic response models, all 9 endpoints, proper error handling.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

import click

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Pydantic response models
# ------------------------------------------------------------------

from pydantic import BaseModel, Field


class FrameworkScoresResponse(BaseModel):
    gottman_risk: float = Field(default=0.0, description="Composite Gottman Four Horsemen risk score")
    gottman_stonewalling: float = Field(default=0.0)
    attachment_style: str = Field(default="unknown")
    attachment_avoidant: float = Field(default=0.0)
    mrni_restrictive_emotionality: float = Field(default=0.0)
    rlt_covert_distress: float = Field(default=0.0)


class InterpretationResponse(BaseModel):
    narrative: str = Field(default="")
    framework_context: str = Field(default="")
    guidance_steps: List[str] = Field(default_factory=list)
    urgency_level: str = Field(default="low")
    confidence_explanation: str = Field(default="")
    counseling_recommended: bool = Field(default=False)


class AudioFeaturesResponse(BaseModel):
    duration_seconds: float = Field(default=0.0)
    f0_mean: float = Field(default=0.0)
    flat_affect_score: float = Field(default=0.0)
    brevity_index: float = Field(default=0.0)
    pause_ratio: float = Field(default=0.0)
    speech_rate_wpm: float = Field(default=0.0)
    rms: float = Field(default=0.0)


class AnalysisResponse(BaseModel):
    session_id: str = Field(default="")
    behavior_label: str = Field(default="uncertain")
    confidence: float = Field(default=0.0)
    secondary_label: str = Field(default="")
    secondary_confidence: float = Field(default=0.0)
    all_probabilities: dict = Field(default_factory=dict)
    framework_scores: FrameworkScoresResponse = Field(default_factory=FrameworkScoresResponse)
    incongruence_score: float = Field(default=0.0)
    incongruence_phrase: str = Field(default="")
    safety_gate_triggered: bool = Field(default=False)
    emotion_label: str = Field(default="unknown")
    emotion_confidence: float = Field(default=0.0)
    interpretation: InterpretationResponse = Field(default_factory=InterpretationResponse)
    audio_features: AudioFeaturesResponse = Field(default_factory=AudioFeaturesResponse)


class CostSummaryResponse(BaseModel):
    total_usd: float = Field(default=0.0)
    by_provider: dict = Field(default_factory=dict)
    period_days: int = Field(default=30)


class StatsResponse(BaseModel):
    total_sessions: int = Field(default=0)
    known_papers: int = Field(default=0)
    total_llm_cost_usd: float = Field(default=0.0)
    label_distribution: dict = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = Field(default="ok")
    agent: str = Field(default="partner-decode-male-agent")
    version: str = Field(default="1.0.0")
    port: int = Field(default=8012)


class KnowledgeUpdateResponse(BaseModel):
    papers_added: int = Field(default=0)
    errors: List[str] = Field(default_factory=list)


# ------------------------------------------------------------------
# FastAPI app factory
# ------------------------------------------------------------------

def create_app():
    from fastapi import FastAPI, File, UploadFile, HTTPException
    from fastapi.responses import PlainTextResponse
    import tempfile, os

    from agent.orchestrator import MalePartnerDecodeOrchestrator

    app = FastAPI(
        title="partner-decode-male-agent",
        description="Multimodal male partner communication decoder \u2014 Cluster G",
        version="1.0.0",
    )
    orchestrator = MalePartnerDecodeOrchestrator()

    # ---- Request models ----
    class AnalyzeTextRequest(BaseModel):
        text: str
        partner_name: Optional[str] = None

    class AnalyzeFileRequest(BaseModel):
        audio_path: str
        video_path: Optional[str] = None
        text: Optional[str] = None

    class AnalyzeMicRequest(BaseModel):
        duration: float = 10.0
        text: Optional[str] = None

    # ---- Endpoints ----

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ok", agent="partner-decode-male-agent", version="1.0.0", port=8012)

    @app.post("/api/v1/analyze/text", response_model=AnalysisResponse)
    def analyze_text(req: AnalyzeTextRequest):
        try:
            result = orchestrator.analyze_file(text=req.text)
            return _to_response(result)
        except Exception as exc:
            logger.error("analyze_text error: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/v1/analyze/file", response_model=AnalysisResponse)
    def analyze_file(req: AnalyzeFileRequest):
        try:
            result = orchestrator.analyze_file(
                audio_path=req.audio_path,
                video_path=req.video_path,
                text=req.text,
            )
            return _to_response(result)
        except Exception as exc:
            logger.error("analyze_file error: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/v1/analyze/upload", response_model=AnalysisResponse)
    async def analyze_upload(file: UploadFile = File(...), text: Optional[str] = None):
        suffix = Path(file.filename).suffix if file.filename else ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            result = orchestrator.analyze_file(audio_path=tmp_path, text=text)
            return _to_response(result)
        except Exception as exc:
            logger.error("analyze_upload error: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    @app.post("/api/v1/analyze/microphone", response_model=AnalysisResponse)
    def analyze_microphone(req: AnalyzeMicRequest):
        try:
            result = orchestrator.analyze_microphone(duration=req.duration, text=req.text)
            return _to_response(result)
        except Exception as exc:
            logger.error("analyze_microphone error: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/v1/partner/profile")
    def partner_profile(partner_name: Optional[str] = None):
        """Get recent behavioral profile for a named partner or overall."""
        try:
            mem = orchestrator._get_memory()
            sessions = mem.get_recent_sessions(limit=50)
            if partner_name:
                sessions = [s for s in sessions if s.get("partner_name") == partner_name]
            if not sessions:
                return {"profile": "no_data", "sessions_analyzed": 0}
            label_counts = {}
            for s in sessions:
                label = s.get("behavior_label", "unknown")
                label_counts[label] = label_counts.get(label, 0) + 1
            avg_confidence = sum(s.get("confidence", 0) for s in sessions) / len(sessions)
            return {
                "profile": {
                    "total_sessions": len(sessions),
                    "label_distribution": label_counts,
                    "avg_confidence": avg_confidence,
                    "most_common": max(label_counts, key=label_counts.get),
                    "avg_flat_affect": sum(s.get("flat_affect_score", 0) for s in sessions) / len(sessions),
                    "avg_brevity_index": sum(s.get("brevity_index", 0) for s in sessions) / len(sessions),
                },
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/v1/sessions")
    def get_sessions(limit: int = 20):
        try:
            mem = orchestrator._get_memory()
            return mem.get_recent_sessions(limit=limit)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/v1/knowledge/update", response_model=KnowledgeUpdateResponse)
    def update_knowledge():
        result = orchestrator.update_knowledge()
        return KnowledgeUpdateResponse(
            papers_added=result.get("papers_added", 0),
            errors=result.get("errors", []),
        )

    @app.get("/api/v1/cost", response_model=CostSummaryResponse)
    def cost_report():
        report = orchestrator.get_cost_report()
        return CostSummaryResponse(
            total_usd=report.get("total_usd", 0.0),
            by_provider=report.get("by_provider", {}),
            period_days=report.get("period_days", 30),
        )

    @app.get("/api/v1/stats", response_model=StatsResponse)
    def stats():
        s = orchestrator.get_stats()
        return StatsResponse(
            total_sessions=s.get("total_sessions", 0),
            known_papers=s.get("known_papers", 0),
            total_llm_cost_usd=s.get("total_llm_cost_usd", 0.0),
            label_distribution=s.get("label_distribution", {}),
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return orchestrator.get_prometheus_metrics()

    return app, orchestrator


def _to_response(result: dict) -> AnalysisResponse:
    """Convert orchestrator dict to Pydantic response model."""
    fs = result.get("framework_scores", {})
    interp = result.get("interpretation", {})
    af = result.get("audio_features", {})
    return AnalysisResponse(
        session_id=result.get("session_id", ""),
        behavior_label=result.get("behavior_label", "uncertain"),
        confidence=result.get("confidence", 0.0),
        secondary_label=result.get("secondary_label", ""),
        secondary_confidence=result.get("secondary_confidence", 0.0),
        all_probabilities=result.get("all_probabilities", {}),
        framework_scores=FrameworkScoresResponse(
            gottman_risk=fs.get("gottman_risk", 0.0),
            gottman_stonewalling=fs.get("gottman_stonewalling", 0.0),
            attachment_style=fs.get("attachment_style", "unknown"),
            attachment_avoidant=fs.get("attachment_avoidant", 0.0),
            mrni_restrictive_emotionality=fs.get("mrni_restrictive_emotionality", 0.0),
            rlt_covert_distress=fs.get("rlt_covert_distress", 0.0),
        ),
        incongruence_score=result.get("incongruence_score", 0.0),
        incongruence_phrase=result.get("incongruence_phrase", ""),
        safety_gate_triggered=result.get("safety_gate_triggered", False),
        emotion_label=result.get("emotion_label", "unknown"),
        emotion_confidence=result.get("emotion_confidence", 0.0),
        interpretation=InterpretationResponse(
            narrative=interp.get("narrative", ""),
            framework_context=interp.get("framework_context", ""),
            guidance_steps=interp.get("guidance_steps", []),
            urgency_level=interp.get("urgency_level", "low"),
            confidence_explanation=interp.get("confidence_explanation", ""),
            counseling_recommended=interp.get("counseling_recommended", False),
        ),
        audio_features=AudioFeaturesResponse(
            duration_seconds=af.get("duration_seconds", 0.0),
            f0_mean=af.get("f0_mean", 0.0),
            flat_affect_score=af.get("flat_affect_score", 0.0),
            brevity_index=af.get("brevity_index", 0.0),
            pause_ratio=af.get("pause_ratio", 0.0),
            speech_rate_wpm=af.get("speech_rate_wpm", 0.0),
            rms=af.get("rms", 0.0),
        ),
    )


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

@click.group()
def cli():
    """partner-decode-male-agent CLI"""


@cli.command()
@click.option("--audio", "-a", default=None, help="Path to audio file")
@click.option("--video", "-v", default=None, help="Path to video file (optional)")
@click.option("--text", "-t", default=None, help="Text transcript or direct text input")
def analyze(audio, video, text):
    """Analyze male partner communication from audio/video/text."""
    from agent.orchestrator import MalePartnerDecodeOrchestrator
    orch = MalePartnerDecodeOrchestrator()
    result = orch.analyze_file(audio_path=audio, video_path=video, text=text)
    _print_result(result)


@cli.command()
@click.option("--duration", "-d", default=10.0, help="Recording duration in seconds")
@click.option("--text", "-t", default=None, help="Optional text transcript")
def listen(duration, text):
    """Capture from microphone and analyze."""
    from agent.orchestrator import MalePartnerDecodeOrchestrator
    orch = MalePartnerDecodeOrchestrator()
    click.echo(f"Recording for {duration}s... (speak now)")
    result = orch.analyze_microphone(duration=duration, text=text)
    _print_result(result)


@cli.command()
@click.option("--limit", "-n", default=10)
def history(limit):
    """Show recent analysis sessions."""
    from agent.memory.memory_manager import MemoryManager
    mem = MemoryManager()
    sessions = mem.get_recent_sessions(limit=limit)
    if not sessions:
        click.echo("No sessions found.")
        return
    for s in sessions:
        click.echo(f"[{s.get('created_at', '')[:10]}] {s.get('behavior_label'):20s} conf={s.get('confidence', 0):.0%} urgency={s.get('urgency_level')}")


@cli.command(name="update-knowledge")
def update_knowledge():
    """Run knowledge base update (ArXiv + Semantic Scholar crawl)."""
    from agent.orchestrator import MalePartnerDecodeOrchestrator
    orch = MalePartnerDecodeOrchestrator()
    click.echo("Running knowledge update...")
    result = orch.update_knowledge()
    click.echo(f"Added {result.get('papers_added', 0)} new papers.")


@cli.command(name="cost-report")
def cost_report():
    """Show LLM cost report for the last 30 days."""
    from agent.orchestrator import MalePartnerDecodeOrchestrator
    orch = MalePartnerDecodeOrchestrator()
    report = orch.get_cost_report()
    click.echo(f"Total cost (30d): ${report.get('total_usd', 0):.4f}")
    for provider, data in report.get("by_provider", {}).items():
        click.echo(f"  {provider}: ${data.get('cost_usd', 0):.4f}")


@cli.command()
def profile():
    """Show behavioral profile from recent sessions."""
    from agent.orchestrator import MalePartnerDecodeOrchestrator
    orch = MalePartnerDecodeOrchestrator()
    result = orch.analyze_file(text="__profile__")
    stats = orch.get_stats()
    click.echo(f"Total sessions: {stats.get('total_sessions', 0)}")
    click.echo(f"Known papers: {stats.get('known_papers', 0)}")
    label_dist = stats.get("label_distribution", {})
    if label_dist:
        click.echo("Label distribution:")
        for label, count in sorted(label_dist.items(), key=lambda x: x[1], reverse=True):
            click.echo(f"  {label}: {count}")


@cli.command()
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8012)
@click.option("--start-scheduler", is_flag=True, default=False)
def serve(host, port, start_scheduler):
    """Start REST API server."""
    import uvicorn
    app, orchestrator = create_app()
    if start_scheduler:
        orchestrator.start_scheduler()
    uvicorn.run(app, host=host, port=port)


def _print_result(result: dict):
    label = result.get("behavior_label", "unknown")
    conf = result.get("confidence", 0)
    interp = result.get("interpretation", {})
    urgency = interp.get("urgency_level", "low")
    click.echo(f"\n{'=' * 60}")
    click.echo(f"Pattern:   {label.upper()}")
    click.echo(f"Conf:      {conf:.0%}  |  Urgency: {urgency.upper()}")
    click.echo(f"{'=' * 60}")
    click.echo(f"\n{interp.get('narrative', '')}\n")
    click.echo("Guidance:")
    for i, step in enumerate(interp.get("guidance_steps", []), 1):
        click.echo(f"  {i}. {step}")
    if interp.get("counseling_recommended"):
        click.echo("\n\u26a0  Professional couples counseling recommended.")
    click.echo(f"\nSession ID: {result.get('session_id')}\n")


if __name__ == "__main__":
    cli()
