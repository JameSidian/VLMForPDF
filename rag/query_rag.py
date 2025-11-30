# rag/query_rag.py
import json
import os
import numpy as np
import faiss
from openai import OpenAI
from pathlib import Path

# Get API key from environment variable
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set")
client = OpenAI(api_key=api_key)

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "Embeddings" / "faiss.index"
META_FILE = BASE_DIR / "Embeddings" / "metadata.json"

def load_index():
    index = faiss.read_index(str(INDEX_FILE))
    with open(META_FILE, "r") as f:
        metadata = json.load(f)
    return index, metadata

def embed_query(query: str):
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    return np.array(resp.data[0].embedding, dtype="float32").reshape(1, -1)

def retrieve(query: str, top_k=5):
    index, metadata = load_index()
    q_emb = embed_query(query)
    D, I = index.search(q_emb, top_k)
    results = [metadata[i] for i in I[0]]
    return results

def ask_gpt(query: str, context_chunks):
    context_texts = [f"- {c['text']} (Sheet {c['sheet_id']})" for c in context_chunks]
    context = "\n".join(context_texts)

    prompt = f"""You are an engineering assistant. 
Answer the question using only the provided context from drawings. 
If unsure, say you don't know.

Question: {query}

Context:
{context}
"""

    resp = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "system", "content": "You are a helpful structural engineering assistant."},
            {"role": "user", "content": prompt}
        ]
    )
    return resp.choices[0].message.content

def main():
    print("🔎 RAG Assistant ready! Type 'escape' to quit.\n")
    while True:
        query = input("Enter your question: ")
        if query.strip().lower() == "escape":
            print("👋 Exiting RAG session.")
            break

        results = retrieve(query, top_k=5)

        print("\n📌 Retrieved Context Chunks:")
        for r in results:
            print(f"- ({r['sheet_id']}) {r['text'][:120]}...")

        answer = ask_gpt(query, results)

        print("\n💡 GPT-4 Answer:")
        print(answer)
        print("\n" + "-"*60 + "\n")

if __name__ == "__main__":
    main()
