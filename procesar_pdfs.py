import os, json
from PyPDF2 import PdfReader

data = []
for file in os.listdir("manuales"):
    if file.endswith(".pdf"):
        path = os.path.join("manuales", file)
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        data.append({"file": file, "text": text.strip()})
        print(f"[✓] Procesado: {file}")

with open("corpus_sunat.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("\nCorpus limpio guardado en corpus_sunat.json")

def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks_data = []
for doc in data:
    chunks = chunk_text(doc["text"])
    for i, chunk in enumerate(chunks):
        chunks_data.append({
            "id": f"{doc['file']}_chunk_{i}",
            "text": chunk,
            "source": doc["file"]
        })

with open("corpus_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks_data, f, ensure_ascii=False, indent=2)

print(f"Total de fragmentos creados: {len(chunks_data)}")
print("Archivo guardado en corpus_chunks.json")
