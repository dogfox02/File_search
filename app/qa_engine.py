# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from transformers import AutoModelForCausalLM, AutoTokenizer

from app.models import QAAnswer, SearchResult


DEFAULT_QA_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FIELD_NAMES = {
    "плательщик",
    "получатель",
    "сумма",
    "банк плательщика",
    "банк получателя",
    "идентификационный номер",
    "номер кузова",
    "марка",
    "дата",
    "инн",
    "кпп",
    "бик",
    "сч. №",
}


class QAEngine:
    def __init__(self, model_name: str = DEFAULT_QA_MODEL) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def answer(self, question: str, results: list[SearchResult]) -> QAAnswer | None:
        if not results:
            return None

        context = self._build_context(results)
        if not context.strip():
            return None

        system_prompt = (
            "Ты отвечаешь на вопросы по документам. Используй только переданный контекст. "
            "Сначала используй структурированные данные, затем исходный текст. "
            "Не объясняй значения слов, а находи конкретные данные в документе. "
            "Если вопрос состоит из нескольких частей, ответь на каждую часть. "
            "В автомобильных документах VIN может называться 'идентификационный номер' или 'номер кузова'. "
            "Для банковских полей не отвечай БИК или номером счета, если спрашивают название или город банка. "
            "Если ответа нет в контексте, напиши: не найдено.\n\n"
            "Пример:\n"
            "Контекст: Плательщик Иван Петров. Сумма 1000 рублей.\n"
            "Вопрос: Кто плательщик и какая сумма?\n"
            "Ответ: Плательщик: Иван Петров. Сумма: 1000 рублей."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {question}\nОтвет:"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        output = self.model.generate(
            **inputs,
            max_new_tokens=140,
            do_sample=False,
            no_repeat_ngram_size=4,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated_tokens = output[0][inputs.input_ids.shape[1] :]
        answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if not answer or answer.lower() == "не найдено":
            return None

        return QAAnswer(
            text=answer,
            score=1.0,
            source=results[0],
        )

    def _build_context(self, results: list[SearchResult]) -> str:
        parts = []
        for result in results:
            chunk = result.chunk
            source = chunk.file_name
            if chunk.page:
                source += f", стр. {chunk.page}"
            hints = extract_field_hints(chunk.text)
            if hints:
                parts.append(
                    f"Источник: {source}\n"
                    f"Структурированные данные:\n{hints}"
                )
            else:
                parts.append(f"Источник: {source}\nИсходный текст:\n{chunk.text[:1200]}")
        return "\n\n".join(parts)


def extract_field_hints(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    hints = []

    for index, line in enumerate(lines):
        label = line.lower()
        if label not in FIELD_NAMES:
            continue

        value = find_field_value(lines, index, label)
        if value:
            hints.append(f"{line}: {value}")

    return "\n".join(hints[:20])


def find_field_value(lines: list[str], index: int, label: str) -> str:
    if "банк" in label:
        return previous_bank_value(lines, index)

    if label in {"плательщик", "получатель"}:
        return previous_value(lines, index) or next_value(lines, index)

    return next_value(lines, index) or previous_value(lines, index)


def previous_value(lines: list[str], index: int, max_lines: int = 1) -> str:
    values = []
    cursor = index - 1

    while cursor >= 0 and len(values) < max_lines:
        value = lines[cursor].strip()
        if value and value.lower() not in FIELD_NAMES:
            values.insert(0, value)
        cursor -= 1

    return " ".join(values)


def previous_bank_value(lines: list[str], index: int) -> str:
    values = []
    cursor = index - 1

    while cursor >= 0 and len(values) < 3:
        value = lines[cursor].strip()
        lowered = value.lower()

        if (
            value
            and lowered not in FIELD_NAMES
            and not value.replace(" ", "").isdigit()
            and not lowered.startswith("сч.")
            and not lowered.startswith("бик")
            and not looks_like_money(value)
        ):
            values.insert(0, value)

        cursor -= 1

    value = " ".join(values[-2:])
    if any(marker in value.lower() for marker in ["банк", "bank", "тбанк", "филиал", "пао", "ао "]):
        return value
    return values[-1] if values else ""


def looks_like_money(value: str) -> bool:
    return bool(re.match(r"^\d+([,. -]\d{2})?$", value.strip()))


def next_value(lines: list[str], index: int) -> str:
    cursor = index + 1

    while cursor < len(lines):
        value = lines[cursor].strip()
        if value and value.lower() not in FIELD_NAMES:
            return value
        cursor += 1

    return ""
