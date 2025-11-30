# rag/embed_index.py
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

CHUNKS_FILE = Path("all_chunks.json")

# Create embeddings folder if it doesn't exist
EMBED_DIR = Path("Embeddings")
EMBED_DIR.mkdir(exist_ok=True)

INDEX_FILE = EMBED_DIR / "faiss.index"
META_FILE = EMBED_DIR / "metadata.json"

def main():
    with open(CHUNKS_FILE, "r") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]

    # run OpenAI embedding
    embeddings = []
    for i, t in enumerate(texts):
        resp = client.embeddings.create(
            model="text-embedding-3-small",  # swap to "text-embedding-3-large" if needed
            input=t
        )
        emb = resp.data[0].embedding
        embeddings.append(emb)
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{len(texts)} chunks...")

    X = np.array(embeddings).astype("float32")

    # build FAISS index
    dim = X.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(X)

    # save index and metadata into Embeddings folder
    faiss.write_index(index, str(INDEX_FILE))

    with open(META_FILE, "w") as f:
        json.dump(chunks, f, indent=2)

    print(f"✅ Indexed {len(chunks)} chunks with dimension {dim}")
    print(f"📂 Saved index to {INDEX_FILE}")
    print(f"📂 Saved metadata to {META_FILE}")

if __name__ == "__main__":
    main()
