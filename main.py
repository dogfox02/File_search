# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

from app.answer_builder import build_answer
from app.document_reader import load_documents
from app.qa_engine import QAEngine
from app.search_engine import SearchEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Поиск ответов по папке с документами.")
    parser.add_argument(
        "--folder",
        default="data",
        help="Папка с документами. По умолчанию: data",
    )
    parser.add_argument("--top", type=int, default=5, help="Сколько похожих фрагментов показывать")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folder = Path(args.folder)

    if not folder.exists():
        raise SystemExit(f"Папка не найдена: {folder}")

    chunks, unreadable_files = load_documents(folder)
    if not chunks:
        raise SystemExit("Не удалось прочитать текст ни из одного документа.")

    print(f"Загружено фрагментов: {len(chunks)}")
    if unreadable_files:
        print("Предупреждения:")
        for item in unreadable_files:
            print(f"- {item}")

    print("Загружаю нейросетевую модель для поиска по смыслу...")
    search_engine = SearchEngine(chunks)
    qa_engine = None

    print("\nЗадайте вопрос по документам. Для выхода напишите exit.\n")

    while True:
        question = input("Ваш вопрос: ").strip()
        if question.lower() in {"exit", "quit", "выход"}:
            break
        if not question:
            continue

        results = search_engine.search(question, top_count=args.top)
        print()
        if qa_engine is None:
            print("Загружаю нейросетевую модель для ответа по найденному контексту...")
            qa_engine = QAEngine()
        qa_answer = qa_engine.answer(question, results)
        print(build_answer(results, qa_answer))
        print()


if __name__ == "__main__":
    main()
