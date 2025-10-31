from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

with open("corpus_chunks.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]

print("Generando embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

faiss.write_index(index, "sunat_index.faiss")
print(f"[✓] Índice FAISS creado con {len(texts)} vectores.")
