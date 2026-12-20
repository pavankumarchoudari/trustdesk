"""Vectorless RAG over the policy document.

No embeddings and no vector database. The document's own structure (its headings) is
the index: the agent reads the outline, picks a section by its title, then reads that
section. For a small, well-organized document this is more accurate than similarity
search, the agent can cite the exact section, and there is nothing extra to host.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

POLICY_PATH = Path(os.getenv("TRUSTDESK_POLICY", Path(__file__).resolve().parents[2] / "data" / "policy.md"))
HEADING = re.compile(r"^(#{2,3})\s+(\d+(?:\.\d+)?)\.?\s+(.*)$")


@lru_cache(maxsize=4)
def load_sections(path: str = str(POLICY_PATH)) -> dict[str, dict]:
    """Parse '## 2. Title' / '### 2.1 Title' headings into {section_id: {title, level, body}}."""
    sections: dict[str, dict] = {}
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = HEADING.match(line)
        if m:
            hashes, sid, title = m.groups()
            current = sid
            sections[sid] = {"id": sid, "title": title.strip(), "level": len(hashes) - 1, "body": ""}
        elif current and line.strip():
            sections[current]["body"] += line.strip() + "\n"
    return sections


def outline(path: str = str(POLICY_PATH)) -> list[dict]:
    """The table of contents: what the agent reads first to decide where to look."""
    return [{"id": s["id"], "title": s["title"], "level": s["level"]} for s in load_sections(path).values()]


def read_section(section_id: str, path: str = str(POLICY_PATH)) -> dict:
    sections = load_sections(path)
    sid = section_id.strip().rstrip(".").removeprefix("section ").strip()
    if sid not in sections:
        return {"ok": False, "message": f"There is no section '{section_id}'. Call policy_outline to see valid ids."}
    s = sections[sid]
    children = [c["id"] for c in sections.values() if c["id"].startswith(sid + ".")]
    text = s["body"].strip()
    if not text and children:   # a top-level heading: return its subsections' text too
        text = "\n\n".join(f"{c}: {sections[c]['title']}\n{sections[c]['body'].strip()}" for c in children)
    return {"ok": True, "id": sid, "title": s["title"], "text": text}
