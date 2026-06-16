"""
Research paper crawler for partner-decode-male-agent.
Sources: ArXiv (cs.CL, cs.CV, cs.SD) + Semantic Scholar Graph API.
Weekly update schedule (Sunday 02:00). SHA256 dedup via MemoryManager.
"""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional
import json

logger = logging.getLogger(__name__)

BRAIN_PATH = Path(__file__).parent.parent / "SECOND-KNOWLEDGE-BRAIN.md"

ARXIV_BASE = "https://export.arxiv.org/api/query"
S2_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"

ARXIV_QUERIES = [
    "male emotion recognition speech audio prosody",
    "gender differences speech emotion recognition",
    "facial action unit recognition suppression stoicism",
    "attachment avoidant communication behavior male",
    "male partner communication psychology multimodal",
]

S2_QUERIES = [
    "stonewalling emotional flooding Gottman male relationship",
    "masculine norms restrictive emotionality MRNI communication",
    "attachment theory avoidant dismissing adult males",
    "stoicism emotional suppression men relationships psychology",
    "humor deflection emotional avoidance masculine coping",
]

DOMAIN_KEYWORDS = [
    "male", "masculine", "stoicism", "stonewalling", "emotion suppression",
    "attachment avoidant", "communication male", "humor deflection",
    "withdrawal", "Gottman", "MRNI", "brevity", "flat affect",
    "wav2vec2", "facial action unit",
]


@dataclass
class PaperEntry:
    title: str
    authors: str
    year: str
    venue: str
    url: str
    abstract: str
    key_finding: str
    relevance: str
    sha256: str = ""

    def __post_init__(self):
        if not self.sha256:
            raw = (self.title + self.url).encode()
            self.sha256 = hashlib.sha256(raw).hexdigest()


class KnowledgeUpdater:
    def __init__(self, memory_manager=None):
        self._memory = memory_manager

    def run_once(self) -> dict:
        """Single crawl run. Returns {"papers_added": N, "errors": [...]}."""
        papers: List[PaperEntry] = []
        errors = []

        for query in ARXIV_QUERIES:
            try:
                batch = self._crawl_arxiv(query)
                papers.extend(batch)
                time.sleep(0.5)
            except Exception as exc:
                errors.append(f"ArXiv '{query}': {exc}")

        for query in S2_QUERIES:
            try:
                batch = self._crawl_semantic_scholar(query)
                papers.extend(batch)
                time.sleep(0.3)
            except Exception as exc:
                errors.append(f"S2 '{query}': {exc}")

        papers = self._deduplicate(papers)
        scored = self._score_papers(papers)
        top_papers = scored[:15]

        added = 0
        for paper in top_papers:
            if self._is_known(paper.sha256):
                continue
            self._append_to_brain(paper)
            self._mark_known(paper.sha256, paper.title)
            added += 1

        if added > 0:
            self._log_update(added)

        logger.info("Knowledge update complete: %d new papers added, %d errors", added, len(errors))
        return {"papers_added": added, "errors": errors}

    def start_scheduled(self):
        """APScheduler weekly Sunday 02:00."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            sched = BackgroundScheduler()
            sched.add_job(self.run_once, CronTrigger(day_of_week="sun", hour=2, minute=0))
            sched.start()
            logger.info("Knowledge updater scheduled: weekly Sunday 02:00")
            return sched
        except ImportError:
            logger.warning("apscheduler not installed — scheduled updates disabled")
            return None

    # ------------------------------------------------------------------
    # ArXiv
    # ------------------------------------------------------------------

    def _crawl_arxiv(self, query: str, max_results: int = 10) -> List[PaperEntry]:
        params = urllib.parse.urlencode({
            "search_query": f"all:{query}",
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        url = f"{ARXIV_BASE}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "partner-decode-male/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_data = resp.read()

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(xml_data)
        papers = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            published_el = entry.find("atom:published", ns)
            link_el = entry.find("atom:link[@rel='alternate']", ns)
            authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns) if a.find("atom:name", ns) is not None]

            title = (title_el.text or "").strip().replace("\n", " ")
            abstract = (summary_el.text or "").strip().replace("\n", " ")[:500]
            year = (published_el.text or "")[:4]
            url = link_el.get("href", "") if link_el is not None else ""

            if not title:
                continue
            papers.append(PaperEntry(
                title=title,
                authors=", ".join(authors[:3]),
                year=year,
                venue="arXiv",
                url=url,
                abstract=abstract,
                key_finding=abstract[:100],
                relevance="male communication psychology",
            ))
        return papers

    # ------------------------------------------------------------------
    # Semantic Scholar
    # ------------------------------------------------------------------

    def _crawl_semantic_scholar(self, query: str, limit: int = 10) -> List[PaperEntry]:
        params = urllib.parse.urlencode({
            "query": query,
            "fields": "title,authors,year,externalIds,abstract",
            "limit": limit,
        })
        url = f"{S2_BASE}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "partner-decode-male/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())

        papers = []
        for item in data.get("data", []):
            title = item.get("title", "").strip()
            if not title:
                continue
            authors = ", ".join(
                a.get("name", "") for a in (item.get("authors") or [])[:3]
            )
            year = str(item.get("year") or "")
            abstract = (item.get("abstract") or "")[:500]
            ext_ids = item.get("externalIds") or {}
            doi = ext_ids.get("DOI", "")
            arxiv_id = ext_ids.get("ArXiv", "")
            url = f"https://doi.org/{doi}" if doi else (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")
            papers.append(PaperEntry(
                title=title,
                authors=authors,
                year=year,
                venue="Semantic Scholar",
                url=url,
                abstract=abstract,
                key_finding=abstract[:100],
                relevance="male partner communication",
            ))
        return papers

    # ------------------------------------------------------------------
    # Scoring and dedup
    # ------------------------------------------------------------------

    def _deduplicate(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        seen = set()
        unique = []
        for p in papers:
            if p.sha256 not in seen:
                seen.add(p.sha256)
                unique.append(p)
        return unique

    def _score_papers(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        now = datetime.utcnow()
        scored = []
        for paper in papers:
            # Recency score
            try:
                year = int(paper.year) if paper.year.isdigit() else 2020
                age_days = (now - datetime(year, 1, 1)).days
                recency = max(0.0, 1.0 - age_days / 730)  # 2-year decay
            except Exception:
                recency = 0.3

            # Relevance score
            text = f"{paper.title} {paper.abstract}".lower()
            hits = sum(1 for kw in DOMAIN_KEYWORDS if kw.lower() in text)
            relevance = min(1.0, hits / 4.0)

            paper._score = 0.6 * recency + 0.4 * relevance
            scored.append(paper)

        scored.sort(key=lambda p: getattr(p, "_score", 0), reverse=True)
        return scored

    def _is_known(self, sha256: str) -> bool:
        if self._memory is None:
            return False
        try:
            return self._memory.is_known_paper(sha256)
        except Exception:
            return False

    def _mark_known(self, sha256: str, title: str):
        if self._memory is None:
            return
        try:
            self._memory.mark_paper_known(sha256, title)
        except Exception:
            pass

    def _append_to_brain(self, paper: PaperEntry):
        if not BRAIN_PATH.exists():
            return
        content = BRAIN_PATH.read_text(encoding="utf-8")
        row = (
            f"| {paper.title[:60]} | {paper.authors[:40]} | {paper.year} | "
            f"{paper.venue} | {paper.url} | {paper.key_finding[:80]} | male partner communication |\n"
        )
        insert_marker = "## State-of-the-Art Models"
        if insert_marker in content:
            content = content.replace(
                insert_marker,
                row + "\n" + insert_marker,
            )
        else:
            content += "\n" + row
        BRAIN_PATH.write_text(content, encoding="utf-8")

    def _log_update(self, count: int):
        if not BRAIN_PATH.exists():
            return
        log_section = "## Knowledge Update Log"
        ts = datetime.utcnow().strftime("%Y-%m-%d")
        entry = f"| {ts} | {count} | ArXiv cs.CL+cs.CV+cs.SD + Semantic Scholar | v1.0 |\n"
        content = BRAIN_PATH.read_text(encoding="utf-8")
        if log_section in content:
            idx = content.index(log_section) + len(log_section)
            header_end = content.find("\n", idx) + 1
            content = content[:header_end] + "\n" + entry + content[header_end:]
        else:
            content += f"\n{log_section}\n\n{entry}"
        BRAIN_PATH.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    logging.basicConfig(level=logging.INFO)
    updater = KnowledgeUpdater()
    result = updater.run_once()
    print(f"Added {result['papers_added']} papers. Errors: {result['errors']}")
