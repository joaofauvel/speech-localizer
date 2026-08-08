"""RSS and Atom episode discovery and downloads."""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from defusedxml import ElementTree

if TYPE_CHECKING:
    from collections.abc import Callable
    from xml.etree.ElementTree import Element
from urllib.parse import unquote, urlparse


@dataclass(frozen=True, slots=True)
class Episode:
    """A downloadable podcast episode enclosure."""

    guid: str
    title: str
    published: str
    enclosure_url: str
    filename: str


def _local_name(tag: str) -> str:
    return tag.rsplit("}", maxsplit=1)[-1]


def _child_text(
    element: Element, names: set[str], default: str = ""
) -> str:
    for child in element:
        text = child.text
        if _local_name(child.tag) in names and isinstance(text, str) and text:
            return text.strip()
    return default


def _enclosure_url(element: Element) -> str:
    for child in element:
        if _local_name(child.tag) == "enclosure":
            url = child.attrib.get("url")
            if isinstance(url, str) and url:
                return url
            if child.attrib.get("rel") == "enclosure":
                href = child.attrib.get("href")
                if isinstance(href, str):
                    return href
        if _local_name(child.tag) == "link" and child.attrib.get("rel") == "enclosure":
            href = child.attrib.get("href")
            if isinstance(href, str):
                return href
    return ""


def _safe_filename(title: str, enclosure_url: str) -> str:
    suffix = Path(unquote(urlparse(enclosure_url).path)).suffix or ".audio"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-._") or "episode"
    return f"{stem}{suffix}"


def parse_feed(xml_bytes: bytes) -> list[Episode]:
    """Parse RSS or Atom XML into downloadable episodes."""
    root = ElementTree.fromstring(xml_bytes)
    episodes: list[Episode] = []
    for element in root.iter():
        if _local_name(element.tag) not in {"item", "entry"}:
            continue
        enclosure_url = _enclosure_url(element)
        if not enclosure_url:
            continue
        title = _child_text(element, {"title"}, "episode")
        guid = _child_text(element, {"guid", "id"}, enclosure_url)
        published = _child_text(element, {"pubDate", "published", "updated"})
        episodes.append(
            Episode(
                guid=guid,
                title=title,
                published=published,
                enclosure_url=enclosure_url,
                filename=_safe_filename(title, enclosure_url),
            )
        )
    return episodes


def download_episode(
    episode: Episode,
    destination: Path,
    opener: Callable[[str], Any] = urllib.request.urlopen,
) -> Path:
    """Stream one episode to a destination directory and rename atomically."""
    destination.mkdir(parents=True, exist_ok=True)
    final_path = destination / episode.filename
    if final_path.is_file() and final_path.stat().st_size > 0:
        return final_path

    temporary_path = final_path.with_name(f".{final_path.name}.part")
    try:
        with opener(episode.enclosure_url) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        temporary_path.replace(final_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return final_path
