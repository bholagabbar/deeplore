#!/usr/bin/env python3
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.collection import Collection

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

print("Loading vedanta collection...")
coll = Collection.load("vedanta", API_KEY)

queries = [
    "What is the relationship between vasanas and the three yogas?",
    "I have been feeling doubt and loneliness about the future. What does Vedanta say?",
    "Explain the brasso technique and how it applies to spiritual practice",
]

for i, query in enumerate(queries, 1):
    print(f"\n{'='*80}")
    print(f"QUERY {i}: {query}")
    print('='*80)
    answer = coll.query(query)
    print(answer)
    print()
