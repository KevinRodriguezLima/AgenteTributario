import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import json

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
index = faiss.read_index("sunat_index.faiss")

with open("corpus_chunks.json", "r", encoding="utf-8") as f:
    data = json.load(f)

query = "cómo recuperar mi clave SOL"
query_vec = model.encode([query])
D, I = index.search(np.array(query_vec), k=3)

for idx in I[0]:
    print("-----")
    print(data[idx]["source"])
    print(data[idx]["text"])
