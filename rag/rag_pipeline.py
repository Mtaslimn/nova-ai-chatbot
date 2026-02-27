"""
Nova Hybrid RAG Pipeline
------------------------

Flow:
1. Retrieve documents from ChromaDB
2. Check similarity relevance
3. If relevant → RAG answer
4. Else → Normal LLM fallback
"""

from rag.chroma_store import query_vector_store


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

# similarity threshold
# lower = stricter RAG usage
SIMILARITY_THRESHOLD = 1.2

# minimum useful text size
MIN_CHUNK_LENGTH = 30


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def build_rag_prompt(user_query: str):
    """
    Returns:
        prompt (str)
        used_rag (bool)
        sources (list)
    """

    # query_vector_store MUST return:
    # documents, distances
    documents, distances = query_vector_store(user_query)

    relevant_chunks = []
    sources = []

    # ── relevance filtering ───────────────────
    for doc, score in zip(documents, distances):

        if not doc:
            continue

        if len(doc.strip()) < MIN_CHUNK_LENGTH:
            continue

        # similarity check
        if score <= SIMILARITY_THRESHOLD:
            relevant_chunks.append(doc)
            sources.append(score)

    # ─────────────────────────────────────────
    # ✅ RAG MODE
    # ─────────────────────────────────────────
    if relevant_chunks:

        context = "\n\n---\n\n".join(relevant_chunks)

        prompt = f"""
You are Nova AI assistant.

Use the provided CONTEXT as your PRIMARY source of truth.

Rules:
- Prefer context information first.
- If partially missing, carefully supplement using general knowledge.
- Do NOT ignore the context.
- Give clear and helpful answers.

================ CONTEXT ================
{context}
=========================================

User Question:
{user_query}

Answer:
"""

        return prompt, True, relevant_chunks

    # ─────────────────────────────────────────
    # ✅ GENERAL LLM FALLBACK
    # ─────────────────────────────────────────
    prompt = f"""
You are Nova AI assistant.

Answer normally using your general knowledge.
Be clear, helpful, and conversational.

User Question:
{user_query}

Answer:
"""

    return prompt, False, []