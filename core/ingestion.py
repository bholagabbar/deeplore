# core/ingestion.py
import json
import os
from dataclasses import dataclass
from glob import glob
from typing import Any

import yaml
from llama_index.core import Document


@dataclass
class CollectionConfig:
    name: str
    display_name: str
    data_dir: str
    storage_dir: str
    chunk_sizes: list[int]
    sentence_window_size: int
    similarity_top_k: int
    rerank_top_n: int
    min_score_threshold: float
    embedding_model: str
    reranker: str
    llm_model: str
    llm_answer_model: str
    mcp_tool_name: str
    mcp_description: str
    persona: str
    embedding_dim: int = 1536
    graph_enabled: bool = False
    graph_query_mode: str = "hybrid"

    @classmethod
    def load(cls, collection_name: str, projects_dir: str = "projects") -> "CollectionConfig":
        path = os.path.join(projects_dir, f"{collection_name}.yaml")
        with open(path) as f:
            data = yaml.safe_load(f)
        # Resolve relative paths against the repo root (parent of config_dir)
        repo_root = os.path.dirname(os.path.abspath(projects_dir))
        for key in ("data_dir", "storage_dir"):
            if not os.path.isabs(data[key]):
                data[key] = os.path.join(repo_root, data[key])
        return cls(**data)


def load_collection(config: CollectionConfig) -> tuple[list[Document], list[Document]]:
    """
    Load all JSON files from data_dir.
    Returns (notes_docs, transcript_docs).
    """
    notes_docs = []
    transcript_docs = []

    pattern = os.path.join(config.data_dir, "*.json")
    for path in glob(pattern):
        with open(path) as f:
            raw = json.load(f)

        doc_id = raw.get("id") or raw.get("meeting_id", "")
        title = raw.get("title", "")
        series = raw.get("series") or raw.get("folder_key", "")
        number = raw.get("number", 0)
        date = raw.get("date", "")

        if raw.get("notes"):
            notes_docs.append(Document(
                text=raw["notes"],
                metadata={
                    "doc_id": doc_id,
                    "title": title,
                    "series": series,
                    "number": number,
                    "date": date,
                    "source_type": "notes",
                    "has_transcript": bool(raw.get("transcript", "").strip())
                }
            ))

        if raw.get("transcript", "").strip():
            transcript_docs.append(Document(
                text=raw["transcript"],
                metadata={
                    "doc_id": doc_id,
                    "title": title,
                    "series": series,
                    "number": number,
                    "date": date,
                    "source_type": "transcript"
                }
            ))

    return notes_docs, transcript_docs
