# core/composer.py
from llama_index.core.schema import NodeWithScore
from llama_index.llms.openai_like import OpenAILike

from core.ingestion import CollectionConfig
from core.retrieval import RetrievalResult


BASE_PROMPT = """You are answering a question using the source material below.

Rules:
- Answer directly and confidently. The answer should read as authoritative knowledge, not a guided tour of sources.
- Do not say "In Lecture X..." or "According to..." or "The source mentions..." inline. Just answer.
- Ground every claim in the retrieved material. Do not speculate beyond it.
- Write in flowing prose. No bullet points unless the question explicitly calls for a list.
- Be precise. One sharp answer beats a long hedged one.
- At the end, add a single Sources line citing the relevant lectures or sections by name. Keep it brief.

{persona}"""


ANSWER_PROMPT_WITH_GRAPH = """## Source Material

{graph_section}### Relevant Themes
{themes}

### Notes
{sections}

### Verbatim Transcript
{verbatim}

---
Question: {query}

{base_instructions}

Sources line format: Sources: [Title or Lecture reference, ...]"""

ANSWER_PROMPT = """## Source Material

### Relevant Themes
{themes}

### Notes
{sections}

### Verbatim Transcript
{verbatim}

---
Question: {query}

{base_instructions}

Sources line format: Sources: [Title or Lecture reference, ...]"""


def compose_answer(
    query: str,
    result: RetrievalResult,
    config: CollectionConfig,
    llm: OpenAILike,
) -> str:
    themes_text = "\n\n".join([
        f"{doc['title']} ({doc['date']})\n{doc['summary']}"
        for doc in result.themes
    ])

    sections_text = "\n\n---\n\n".join([
        f"{n.metadata.get('title', 'Unknown')}:\n{n.text}"
        for n in result.sections
    ])

    verbatim_text = "\n\n---\n\n".join([
        f"{n.metadata.get('title', 'Unknown')}:\n{n.text}"
        for n in result.verbatim
    ])

    if not sections_text and not verbatim_text:
        sections_text = "(No specific sections retrieved)"
        verbatim_text = "(No transcript sections retrieved)"

    base_instructions = BASE_PROMPT.format(persona=config.persona.strip())

    graph_context = getattr(result, "graph_context", "")

    if graph_context:
        graph_section = f"## Knowledge Graph Context\n{graph_context}\n\n"
        prompt = ANSWER_PROMPT_WITH_GRAPH.format(
            graph_section=graph_section,
            themes=themes_text or "(No themes found)",
            sections=sections_text,
            verbatim=verbatim_text,
            query=query,
            base_instructions=base_instructions,
        )
    else:
        prompt = ANSWER_PROMPT.format(
            themes=themes_text or "(No themes found)",
            sections=sections_text,
            verbatim=verbatim_text,
            query=query,
            base_instructions=base_instructions,
        )

    answer_llm = OpenAILike(
        model=config.llm_answer_model,
        api_key=llm.api_key,
        api_base="https://openrouter.ai/api/v1",
        context_window=200000,
    )

    return answer_llm.complete(prompt).text
