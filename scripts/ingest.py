#!/usr/bin/env python3
# scripts/ingest.py
"""CLI to build indexes from raw data."""
import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ingestion import CollectionConfig, load_collection
from core.indexing import CollectionIndexer
from llama_index.core import Settings


def main():
    parser = argparse.ArgumentParser(description="Ingest a knowledge collection")
    parser.add_argument("--collection", required=True, help="Collection name (e.g. vedanta)")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY"),
                        help="OpenRouter API key (LLM calls)")
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="OpenAI API key (embeddings)")
    parser.add_argument("--projects-dir", default="projects", help="Projects directory")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: OpenRouter API key required (--api-key or OPENROUTER_API_KEY env var)")
        sys.exit(1)
    if not args.openai_api_key:
        print("Error: OpenAI API key required for embeddings (--openai-api-key or OPENAI_API_KEY env var)")
        sys.exit(1)

    print(f"Loading config for collection: {args.collection}")
    config = CollectionConfig.load(args.collection, args.projects_dir)

    print(f"Loading documents from: {config.data_dir}")
    notes_docs, transcript_docs = load_collection(config)
    print(f"Loaded {len(notes_docs)} notes docs and {len(transcript_docs)} transcript docs")

    if not notes_docs and not transcript_docs:
        print("Error: No documents found!")
        sys.exit(1)

    indexer = CollectionIndexer(config, args.api_key, args.openai_api_key)
    indexer.build(notes_docs, transcript_docs)

    print(f"\nIngestion complete! Indexes stored in: {config.storage_dir}")


if __name__ == "__main__":
    main()
