# -*- coding: utf-8 -*-

from __future__ import annotations

import re
from pathlib import Path

import fitz

from app.models import Chunk


SUPPORTED_EXTENSIONS = {".pdf"}


def clean_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def read_pdf(path: Path) -> list[tuple[int | None, str]]:
    pages = []
    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text())
            if text:
                pages.append((page_number, text))
    return pages


def split_into_chunks(text: str, max_words: int = 120, overlap: int = 30) -> list[str]:
    lines = text.splitlines()
    words = text.split()

    if len(words) <= max_words:
        return [text]

    chunks = []
    current_lines = []
    current_size = 0

    for line in lines:
        line_size = len(line.split())
        if current_lines and current_size + line_size > max_words:
            chunks.append("\n".join(current_lines))
            overlap_lines = take_overlap_lines(current_lines, overlap)
            current_lines = overlap_lines
            current_size = sum(len(item.split()) for item in current_lines)

        current_lines.append(line)
        current_size += line_size

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def take_overlap_lines(lines: list[str], overlap_words: int) -> list[str]:
    result = []
    size = 0

    for line in reversed(lines):
        result.insert(0, line)
        size += len(line.split())
        if size >= overlap_words:
            break

    return result


def load_documents(folder: Path) -> tuple[list[Chunk], list[str]]:
    chunks: list[Chunk] = []
    unreadable_files: list[str] = []

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            pages = read_pdf(path)
        except Exception as error:
            unreadable_files.append(f"{path.name}: {error}")
            continue

        if not pages:
            unreadable_files.append(f"{path.name}: текст не найден, возможно это скан")
            continue

        for page, text in pages:
            for chunk_text in split_into_chunks(text):
                chunks.append(Chunk(file_name=path.name, page=page, text=chunk_text))

    return chunks, unreadable_files
