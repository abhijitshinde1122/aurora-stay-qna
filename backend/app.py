
from pathlib import Path
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag_utils import retrieve, rag

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = str(BASE_DIR / "faiss_index")

# ---------------------------------------------------------
# Initialize Flask app, embeddings, and FAISS index
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True,
)
print(f"Vectors stored: {vectorstore.index.ntotal}")


def _parse_payload():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (jsonify({"error": "Invalid or missing JSON body."}), 400)
    query = (data.get("query") or "").strip()
    if not query:
        return None, (jsonify({"error": "Field 'query' is required."}), 400)
    return data, None


@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data, err = _parse_payload()
    if err:
        return err

    query = data["query"].strip()
    k = int(data.get("k", 4))

    chunks = retrieve(query=query, vectorstore=vectorstore, k=k)
    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks,
    })


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data, err = _parse_payload()
    if err:
        return err

    query = data["query"].strip()
    k = int(data.get("k", 4))
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))

    answer_text, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore,
    )

    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer_text,
    })


@rag_api.post("/v1/answer")
def answer():
    data, err = _parse_payload()
    if err:
        return err

    query = data["query"].strip()
    k = int(data.get("k", 4))
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))

    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore,
    )

    return jsonify({"answer": generated_answer})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=5000, debug=False)
