from sentence_transformers import SentenceTransformer
import faiss, numpy as np, json
from openai import OpenAI
import os
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
index = faiss.read_index("sunat_index.faiss")
with open("corpus_chunks.json", "r", encoding="utf-8") as f:
    data = json.load(f)

def buscar_contextos(query, k=3):
    query_vec = model.encode([query])
    D, I = index.search(np.array(query_vec), k)
    return [data[idx]["text"] for idx in I[0]]

def generar_respuesta(query):
    contextos = buscar_contextos(query)
    prompt = f"""
Eres un asistente tributario especializado en SUNAT Perú.
Usa el contexto a continuación para responder de manera clara, con pasos y citas breves del manual y de ninguna manera puedes responder preguntas cuya respuesta no esté incluida en el contexto que recibirás.

Consulta: {query}

Contexto:
{chr(10).join(contextos)}

Responde de manera breve, útil y formal:
    """
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    pregunta = input("Pregunta del usuario: ")
    respuesta = generar_respuesta(pregunta)
    print("\n🧾 Respuesta :\n", respuesta)
