import chromadb
from sentence_transformers import SentenceTransformer
import os


# ─────────────────────────────────────────
# EMBEDDING MODEL
# ─────────────────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")


# ─────────────────────────────────────────
# CHROMA CLIENT
# ─────────────────────────────────────────
chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="nova_docs"
)


# ─────────────────────────────────────────
# LOAD DOCUMENTS
# ─────────────────────────────────────────
def load_documents():
    """
    Load all .txt files from /data folder
    """

    docs = []
    folder = "data"

    if not os.path.exists(folder):
        os.makedirs(folder)
        return docs

    for file in os.listdir(folder):
        if file.endswith(".txt"):

            path = os.path.join(folder, file)

            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()

                if text:
                    docs.append(text)

    return docs


# ─────────────────────────────────────────
# CREATE VECTOR STORE
# ─────────────────────────────────────────
def create_vector_store():
    """
    Embed documents and store in ChromaDB
    """

    # ✅ Prevent duplicate indexing
    if collection.count() > 0:
        print(f"✅ ChromaDB already contains {collection.count()} documents")
        return

    docs = load_documents()

    if not docs:
        print("⚠️ No documents found in /data")
        return

    embeddings = model.encode(docs).tolist()

    for i, doc in enumerate(docs):
        collection.add(
            documents=[doc],
            embeddings=[embeddings[i]],
            ids=[str(i)]
        )

    print(f"✅ Indexed {len(docs)} documents into ChromaDB")


# ─────────────────────────────────────────
# QUERY VECTOR STORE (IMPORTANT FIX)
# ─────────────────────────────────────────
def query_vector_store(query: str):
    """
    Returns:
        documents (list[str])
        distances (list[float])
    """

    if collection.count() == 0:
        return [], []

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(3, collection.count())
    )

    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return documents, distances