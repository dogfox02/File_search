# -*- coding: utf-8 -*-

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from sentence_transformers import SentenceTransformer, util

from app.models import Chunk, SearchResult


DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SearchEngine:
    def __init__(self, chunks: list[Chunk], model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.chunk_embeddings = self.model.encode(
            [chunk.search_text for chunk in chunks],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    def search(self, question: str, top_count: int = 3) -> list[SearchResult]:
        question_embedding = self.model.encode(
            question,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        scores = util.cos_sim(question_embedding, self.chunk_embeddings)[0]
        best_results = scores.topk(k=min(top_count, len(self.chunks)))

        return [
            SearchResult(
                chunk=self.chunks[int(index)],
                score=float(score),
            )
            for score, index in zip(best_results.values, best_results.indices)
            if float(score) > 0
        ]
