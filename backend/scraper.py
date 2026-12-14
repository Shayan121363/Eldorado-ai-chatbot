"""Website knowledge extractor for Eldorado.gg Fortnite Boosting."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag

from backend.config import BUNDLED_KNOWLEDGE_FILE, KNOWLEDGE_FILE, settings


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def check_robots_txt(target_url: str, user_agent: str, timeout: int = 10) -> bool:
    """Verify that scraping target_url is permitted by the site's robots.txt."""
    parsed = urlparse(target_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    rp = RobotFileParser()
    rp.set_url(robots_url)

    try:
        resp = requests.get(
            robots_url,
            headers={"User-Agent": user_agent},
            timeout=timeout,
        )
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
            return rp.can_fetch(user_agent, target_url)
        # If robots.txt is missing (404), crawling public pages is generally allowed
        if resp.status_code == 404:
            return True
        return False
    except requests.RequestException:
        # Fail closed if robots.txt cannot be reached
        return False


def _extract_sections(soup: BeautifulSoup) -> list[dict[str, str]]:
    """Extract ordered heading + body text sections from the HTML document."""
    # Remove non-visible or purely decorative elements
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "button", "input", "form"]):
        tag.decompose()

    # Prefer <main> if present to avoid navigation chrome; fallback to <body>
    root: Tag = soup.find("main") or soup.find("body") or soup

    sections: list[dict[str, str]] = []
    current_heading = "Overview"
    current_level = "h1"
    current_lines: list[str] = []
    seen_lines: set[str] = set()

    def flush_section() -> None:
        if current_lines:
            sections.append(
                {
                    "heading": current_heading,
                    "level": current_level,
                    "content": "\n".join(current_lines),
                }
            )

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        # Skip elements inside nav or footer
        if el.find_parent(["nav", "footer"]):
            continue

        text = _clean_text(el.get_text(" ", strip=True))
        if not text or len(text) < 3:
            continue

        if el.name in {"h1", "h2", "h3", "h4"}:
            flush_section()
            current_heading = text
            current_level = el.name
            current_lines = []
        else:
            if text not in seen_lines:
                seen_lines.add(text)
                prefix = "- " if el.name == "li" else ""
                current_lines.append(f"{prefix}{text}")

    flush_section()
    return sections


def scrape_eldorado_page(url: str | None = None) -> dict[str, Any]:
    """
    Scrape public Fortnite Boosting information from Eldorado.gg,
    respecting robots.txt, and save structured knowledge to disk.
    """
    target_url = url or settings.target_url

    if not check_robots_txt(target_url, settings.user_agent, settings.request_timeout):
        raise PermissionError(
            f"Scraping blocked by robots.txt for URL: {target_url}"
        )

    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    response = requests.get(target_url, headers=headers, timeout=settings.request_timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    title = _clean_text(soup.title.string) if soup.title and soup.title.string else "Eldorado.gg Fortnite Boosting"
    meta_desc_tag = soup.find("meta", attrs={"name": "description"})
    meta_description = (
        _clean_text(meta_desc_tag.get("content", ""))
        if isinstance(meta_desc_tag, Tag)
        else ""
    )

    sections = _extract_sections(soup)

    # Build a clean Markdown-formatted full_text for RAG chunking
    text_blocks = [f"# {title}"]
    if meta_description:
        text_blocks.append(f"Summary: {meta_description}")
    text_blocks.append(f"Source URL: {target_url}")

    for sec in sections:
        text_blocks.append(f"\n## {sec['heading']}\n{sec['content']}")

    full_text = "\n".join(text_blocks).strip()

    knowledge: dict[str, Any] = {
        "source_url": target_url,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "title": title,
        "meta_description": meta_description,
        "section_count": len(sections),
        "sections": sections,
        "full_text": full_text,
    }

    KNOWLEDGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_FILE.write_text(
        json.dumps(knowledge, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return knowledge


def load_saved_knowledge() -> dict[str, Any] | None:
    """Load previously scraped knowledge from writable storage or bundled repo data."""
    for path in (KNOWLEDGE_FILE, BUNDLED_KNOWLEDGE_FILE):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    data = scrape_eldorado_page()
    print(f"Scraped '{data['title']}' -> {data['section_count']} sections saved to {KNOWLEDGE_FILE}")
    print(f"Total text length: {len(data['full_text'])} characters")
