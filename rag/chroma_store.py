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
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="nova_docs"
)

pdf_collection = chroma_client.get_or_create_collection(
    name="nova_pdf_docs"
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
# PDF DOCUMENT STORAGE
# ─────────────────────────────────────────
def add_pdf_chunks(username: str, document_id: str, chunks: list):
    """
    Store PDF text chunks in ChromaDB for a specific user.
    """

    # Remove existing chunks if this document is being uploaded again
    existing = pdf_collection.get(
        where={
            "$and": [
                {"username": username},
                {"document_id": document_id}
            ]
        }
    )

    if existing["ids"]:
        pdf_collection.delete(ids=existing["ids"])

    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        return

    embeddings = model.encode(texts).tolist()

    ids = [
        f"{username}_{document_id}_{index}"
        for index in range(len(texts))
    ]

    metadatas = [
        {
            "username": username,
            "document_id": document_id,
            "page": chunk["page"],
            "source": chunk["source"]
        }
        for chunk in chunks
    ]

    pdf_collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Indexed {len(texts)} PDF chunks for {username}")


def delete_pdf_document(username: str, document_id: str):
    """
    Delete a user's PDF chunks from ChromaDB.
    """

    results = pdf_collection.get(
        where={
            "$and": [
                {"username": username},
                {"document_id": document_id}
            ]
        }
    )

    if results["ids"]:
        pdf_collection.delete(ids=results["ids"])
        return True

    return False


# ─────────────────────────────────────────
# QUERY VECTOR STORE
# ─────────────────────────────────────────
def query_vector_store(
    query: str,
    username: str = None,
    include_metadata: bool = False
):
    """
    Search TXT documents and, when a username is supplied,
    that user's PDF documents.

    Returns:
        documents, distances
    Or, when include_metadata=True:
        documents, distances, metadatas
    """

    documents = []
    distances = []
    metadatas = []

    query_embedding = model.encode([query]).tolist()

    # Search existing TXT documents
    if collection.count() > 0:
        txt_results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(3, collection.count())
        )

        txt_docs = txt_results.get("documents", [[]])[0]
        txt_distances = txt_results.get("distances", [[]])[0]

        documents.extend(txt_docs)
        distances.extend(txt_distances)
        metadatas.extend([{"source": "txt"} for _ in txt_docs])

        # Search only this user's PDF documents
    if username and pdf_collection.count() > 0:
        pdf_results = pdf_collection.query(
            query_embeddings=query_embedding,
            n_results=min(5, pdf_collection.count()),
            where={"username": username}
        )

        pdf_docs = pdf_results.get("documents", [[]])[0]
        pdf_distances = pdf_results.get("distances", [[]])[0]
        pdf_metadatas = pdf_results.get("metadatas", [[]])[0]

        documents.extend(pdf_docs)
        distances.extend(pdf_distances)
        metadatas.extend(pdf_metadatas)

    # Sort results by similarity distance
    results = sorted(
        zip(documents, distances, metadatas),
        key=lambda item: item[1]
    )[:5]

    documents = [item[0] for item in results]
    distances = [item[1] for item in results]
    metadatas = [item[2] for item in results]

    if include_metadata:
        return documents, distances, metadatas

    return documents, distances
