#!/usr/bin/env python3
# scripts/ingest.py
"""CLI to build indexes from raw data."""
import argparse
import asyncio
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ingestion import CollectionConfig, load_collection
from core.indexing import CollectionIndexer, GraphIndexer
from llama_index.core import Settings


def main():
    parser = argparse.ArgumentParser(description="Ingest a knowledge collection")
    parser.add_argument("--collection", required=True, help="Collection name (e.g. vedanta)")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY"),
                        help="OpenRouter API key")
    parser.add_argument("--projects-dir", default="projects", help="Projects directory")
    parser.add_argument(
        "--graph",
        action="store_true",
        default=False,
        help="Build knowledge graph (LightRAG) from notes docs after vector index build",
    )
    args = parser.parse_args()

    if not args.api_key:
        print("Error: OpenRouter API key required (--api-key or OPENROUTER_API_KEY env var)")
        sys.exit(1)

    print(f"Loading config for collection: {args.collection}")
    config = CollectionConfig.load(args.collection, args.projects_dir)

    print(f"Loading documents from: {config.data_dir}")
    notes_docs, transcript_docs = load_collection(config)
    print(f"Loaded {len(notes_docs)} notes docs and {len(transcript_docs)} transcript docs")

    if not notes_docs and not transcript_docs:
        print("Error: No documents found!")
        sys.exit(1)

    indexer = CollectionIndexer(config, args.api_key)
    indexer.build(notes_docs, transcript_docs)

    if args.graph:
        print("\nBuilding knowledge graph (LightRAG) from notes docs...")
        print(f"  {len(notes_docs)} notes docs will be indexed (transcripts excluded)")
        graph_indexer = GraphIndexer(config, args.api_key)
        asyncio.run(graph_indexer.build(notes_docs))
        print(f"Knowledge graph stored in: {config.storage_dir}/lightrag/")
        print("To enable graph queries, set graph_enabled: true in your project YAML.")

    print(f"\nIngestion complete! Indexes stored in: {config.storage_dir}")


if __name__ == "__main__":
    main()
