# -*- coding: utf-8 -*-

from __future__ import annotations

from app.models import QAAnswer, SearchResult


def format_source(result: SearchResult) -> str:
    source = result.chunk.file_name
    if result.chunk.page:
        source += f", стр. {result.chunk.page}"
    return source


def build_answer(results: list[SearchResult], qa_answer: QAAnswer | None = None) -> str:
    if not results:
        return "Не нашел подходящую информацию в документах."

    if qa_answer:
        lines = [
            f"Ответ: {qa_answer.text}",
            "",
            "Фрагменты, на которых основан ответ:",
        ]
        for result in results:
            lines.append(f"- {format_source(result)}")
        return "\n".join(lines)

    best_result = results[0]
    lines = [
        "Самый подходящий фрагмент:",
        best_result.chunk.text[:1000],
        f"Источник: {format_source(best_result)}",
    ]

    if len(results) > 1:
        lines.append("")
        lines.append("Еще похожие места:")
        for result in results[1:]:
            lines.append(f"- {format_source(result)}")

    return "\n".join(lines)
