# app.py
import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq

# ------------------------
# Page Config
# ------------------------
st.set_page_config(page_title="Cold Case Detective Bot", layout="centered")
st.title("Cold Case Detective Bot")
st.write(
    "Ask questions about the case. The bot answers ONLY from the provided evidence and cites sources."
)

# ------------------------
# Load Evidence
# ------------------------
evidence_files = {
    "witness_A.txt": "I saw a blue sedan speeding away from the crime scene around 10 PM. The driver looked nervous and was wearing a black jacket.",
    "witness_B.txt": "The car had a broken left tail light. I clearly remember it because it was flickering.",
    "forensics_report.txt": "Glass fragments found at the scene match the rear light assembly of a 2015 Blue Toyota Corolla.",
    "police_log.txt": "At 10:05 PM, a call was received reporting a blue vehicle leaving the area at high speed."
}

# Convert to list of dicts
evidence_data = [{"content": c, "source": f} for f, c in evidence_files.items()]

# ------------------------
# Load Embedding Model (Cached)
# ------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()

# ------------------------
# Build FAISS Index (Cached)
# ------------------------
@st.cache_resource
def build_faiss_index(evidence_data):
    embeddings, sources = [], []
    for item in evidence_data:
        embedding = model.encode(item["content"])
        embeddings.append(embedding)
        sources.append(item)

    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))

    return index, sources

index, sources = build_faiss_index(evidence_data)

# ------------------------
# Groq Client
# ------------------------
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# ------------------------
# Retrieval Function
# ------------------------
def retrieve(query, top_k=3):
    """Retrieve the top-k relevant evidence docs based on query."""
    query_embedding = model.encode(query)
    D, I = index.search(np.array([query_embedding]).astype("float32"), k=top_k)
    results = [sources[i] for i in I[0]]
    return results

# ------------------------
# Build Human-Readable Context
# ------------------------
def build_context(retrieved_docs):
    blocks = []
    for i, doc in enumerate(retrieved_docs, 1):
        blocks.append(f"[Evidence {i}] {doc['source']}:\n{doc['content']}")
    return "\n\n".join(blocks)

# ------------------------
# Ask Question to LLM
# ------------------------
def ask_question(query):
    retrieved_docs = retrieve(query)
    context = build_context(retrieved_docs)

    prompt = f"""
You are a detective assistant.

Use ONLY the evidence provided below.
Do NOT assume or infer anything beyond the evidence.

{context}

Question: {query}

Instructions:
- Combine facts if needed.
- Clearly cite source files in square brackets.
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"Error retrieving answer: {e}"

    return answer, retrieved_docs

# ------------------------
# Maintain Chat History
# ------------------------
if "history" not in st.session_state:
    st.session_state.history = []

query = st.text_input("Enter your question about the case:", placeholder="e.g., What type of car was involved?")

if st.button("Investigate"):
    if not query.strip():
        st.warning("Please enter a question to investigate.")
    else:
        with st.spinner("Investigating evidence..."):
            answer, docs = ask_question(query)
            st.session_state.history.append((query, answer, docs))

# ------------------------
# Display Chat History
# ------------------------
for i, (q, a, docs) in enumerate(st.session_state.history, 1):
    st.markdown(f"**Q{i}: {q}**")
    st.markdown(f"> {a}")
    st.markdown("Sources consulted: " + ", ".join(doc['source'] for doc in docs))
    st.markdown("---")
