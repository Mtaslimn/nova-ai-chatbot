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

def build_rag_prompt(user_query: str, username: str = None):
    """
    Returns:
        prompt (str)
        used_rag (bool)
        sources (list)
    """

    # Search TXT documents and the current user's PDFs
    documents, distances, metadatas = query_vector_store(
        user_query,
        username=username,
        include_metadata=True
    )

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
            You are Nova AI, an intelligent document-based assistant.

            Your task is to answer the user's question using the provided CONTEXT.

            STRICT RULES:
            1. First, check whether the CONTEXT contains the information needed.
            2. If the answer is available in the CONTEXT, answer using that information.
            3. If the answer is only partially available, explain what is
                available and clearly mention what is missing.
            4. Never invent information or pretend it exists in the documents.
            5. If the CONTEXT does not contain enough information to answer,
                respond exactly with: DOCUMENT_CONTEXT_INSUFFICIENT
            6. Keep your answers clear and conversational.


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