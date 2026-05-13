from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

# ── Config ────────────────────────────────────────────────────
GROQ_API_KEY = "your-groq-api-key-here"
client = Groq(api_key=GROQ_API_KEY)

# ── Load Schemes Knowledge Base ───────────────────────────────
with open("schemes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split by scheme blocks
chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

# ── Build FAISS Index ─────────────────────────────────────────
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, convert_to_numpy=True)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# ── App Setup ─────────────────────────────────────────────────
app = FastAPI(title="TN Scheme Finder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryInput(BaseModel):
    question: str
    language: str = "english"
@app.get("/")
def home():
    return {"message": "TN Scheme Finder API is running!"}

@app.post("/find")
def find_scheme(query: QueryInput):
    # Embed the question
    question_embedding = embedder.encode([query.question], convert_to_numpy=True)

    # Search top 5 relevant schemes
    _, indices = index.search(question_embedding, k=5)
    relevant_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(relevant_chunks)

    if query.language == "tamil":
        lang_instruction = "Answer in Tamil language only."
    else:
        lang_instruction = "Answer in English language only."

    prompt = f"""You are a helpful Tamil Nadu Government Scheme Assistant.
A citizen is asking about government schemes they may be eligible for.
Use the scheme information below to give a clear, friendly answer.
List the relevant schemes with:
- Scheme name
- What benefit they get
- How to apply

{lang_instruction}

If no relevant scheme is found, say "I could not find a matching scheme. Please visit your nearest government office."

Scheme Information:
{context}

Citizen's Question: {query.question}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return {"answer": response.choices[0].message.content}
