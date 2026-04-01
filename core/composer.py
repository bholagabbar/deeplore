# core/composer.py
from llama_index.core.schema import NodeWithScore
from llama_index.llms.openai_like import OpenAILike

from core.ingestion import CollectionConfig
from core.retrieval import RetrievalResult


ANSWER_PROMPT = """## Lecture Context (themes of most relevant lectures)
{themes}

## Relevant Teaching (from structured notes)
{sections}

## Verbatim Transcript (speaker's actual words)
{verbatim}

---
Question: {query}

{persona}

Important: End every answer with exactly this line:
— 📚 deeplore (grounded in {collection_name} notes + transcripts)"""


def compose_answer(
    query: str,
    result: RetrievalResult,
    config: CollectionConfig,
    llm: OpenAILike,
) -> str:
    themes_text = "\n\n".join([
        f"**{doc['title']}** ({doc['date']})\n{doc['summary']}"
        for doc in result.themes
    ])

    sections_text = "\n\n---\n\n".join([
        f"From **{n.metadata.get('title', 'Unknown')}**:\n{n.text}"
        for n in result.sections
    ])

    verbatim_text = "\n\n---\n\n".join([
        f"From **{n.metadata.get('title', 'Unknown')}** (transcript):\n{n.text}"
        for n in result.verbatim
    ])

    if not sections_text and not verbatim_text:
        sections_text = "(No specific sections retrieved)"
        verbatim_text = "(No transcript sections retrieved)"

    prompt = ANSWER_PROMPT.format(
        themes=themes_text or "(No themes found)",
        sections=sections_text,
        verbatim=verbatim_text,
        query=query,
        persona=config.persona,
        collection_name=config.display_name,
    )

    answer_llm = OpenAILike(
        model=config.llm_answer_model,
        api_key=llm.api_key,
        api_base="https://openrouter.ai/api/v1",
        context_window=200000,
    )

    return answer_llm.complete(prompt).text
