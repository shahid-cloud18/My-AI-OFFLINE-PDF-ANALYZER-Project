import streamlit as st
import PyPDF2
import os
import re
import sqlite3
import logging
import requests
import tempfile
import uuid
from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ✅ Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
st.set_page_config(page_title="📄 Offline PDF Analyzer with Ollama", layout="wide")

# ✅ Embedding Model (from local)
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("local_models/all-MiniLM-L6-v2")

@st.cache_resource
def load_chroma_client():
    return chromadb.Client(Settings(allow_reset=True))

# ✅ Ollama Call
def answer_with_llm(question, context, model="llama3"):
    prompt = f"<s>[INST] Use only the following context to answer:\n\n{context}\n\nQuestion: {question}\n\nAnswer: [/INST]"
    try:
        response = requests.post("http://localhost:11434/api/generate", json={
            "model": model,
            "prompt": prompt,
            "stream": False
        })
        response.raise_for_status()
        return response.json()["response"].strip()
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return "⚠️ Ollama Error: Could not get a response. Is Ollama running?"

# ✅ DB Setup
def get_db_connection():
    try:
        Path("db").mkdir(exist_ok=True)
        conn = sqlite3.connect("db/pdf_analyzer.db")
        conn.row_factory = sqlite3.Row
        return conn
    except Exception as e:
        logger.error(e)
        return None

@st.cache_resource
def setup_database():
    conn = get_db_connection()
    if not conn:
        return False
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS pdf_documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT, upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        file_size INTEGER, page_count INTEGER, content TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS pdf_analysis (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER, word_count INTEGER, char_count INTEGER,
        keywords TEXT, analysis_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (document_id) REFERENCES pdf_documents(id))''')
    conn.commit()
    conn.close()
    return True

# ✅ Extract PDF
def extract_text_from_pdf(pdf_bytes):
    try:
        tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.pdf")
        with open(tmp_path, "wb") as f:
            f.write(pdf_bytes)
        text = ""
        with open(tmp_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                content = page.extract_text()
                if content:
                    text += content + "\n\n"
        os.remove(tmp_path)
        return text, len(reader.pages)
    except Exception as e:
        logger.error(f"PDF extract error: {e}")
        return "", 0

# ✅ Text Analysis
def analyze_text(text):
    try:
        words = re.findall(r'\b\w+\b', text.lower())
        word_count = len(words)
        char_count = len(text)
        freq = {w: words.count(w) for w in set(words) if len(w) > 3}
        keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:20]
        return word_count, char_count, ", ".join([f"{k} ({v})" for k, v in keywords])
    except Exception as e:
        logger.error(f"Text analysis error: {e}")
        return 0, 0, ""

def save_pdf_to_database(filename, file_size, page_count, content):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO pdf_documents (filename, file_size, page_count, content) VALUES (?, ?, ?, ?)",
                       (filename, file_size, page_count, content))
        doc_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return doc_id
    except Exception as e:
        logger.error(f"Save PDF DB error: {e}")
        return None

def save_analysis_to_database(document_id, word_count, char_count, keywords):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO pdf_analysis (document_id, word_count, char_count, keywords) VALUES (?, ?, ?, ?)",
                       (document_id, word_count, char_count, keywords))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Save analysis DB error: {e}")
        return False

# ✅ Chunking
def chunk_text(text, chunk_size=500):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) < chunk_size:
            current += sent + " "
        else:
            chunks.append(current.strip())
            current = sent + " "
    if current:
        chunks.append(current.strip())
    return chunks

# ✅ Vector Store
def create_vector_store(chunks, model, client, name="pdf_chunks"):
    try:
        client.reset()
        collection = client.create_collection(name)
        embeddings = model.encode(chunks)
        for i, emb in enumerate(embeddings):
            collection.add(documents=[chunks[i]], embeddings=[emb.tolist()], ids=[f"chunk_{i}"])
        return collection
    except Exception as e:
        logger.error(f"Vector DB error: {e}")
        return None

# ✅ Search
def query_chunks(query, model, collection, top_k=3):
    try:
        q_emb = model.encode([query])[0].tolist()
        result = collection.query(query_embeddings=[q_emb], n_results=top_k)
        return result["documents"][0]
    except Exception as e:
        logger.error(f"Vector query error: {e}")
        return []

# ✅ Streamlit Main App
def main():
    st.title("📄 Offline PDF Analyzer with Ollama")
    st.info("Upload a PDF and ask questions using local models.")

    setup_database()
    model_choice = st.sidebar.selectbox("🧠 Choose Model", ["llama3", "mistral"])

    uploaded_file = st.file_uploader("📤 Upload PDF", type="pdf")

    if uploaded_file:
        text, pages = extract_text_from_pdf(uploaded_file.read())
        if not text.strip():
            st.warning("⚠️ No text extracted.")
            return

        word_count, char_count, keywords = analyze_text(text)
        doc_id = save_pdf_to_database(uploaded_file.name, uploaded_file.size, pages, text)
        save_analysis_to_database(doc_id, word_count, char_count, keywords)

        st.success(f"✅ Extracted {pages} pages.")
        st.text_area("📘 PDF Preview", text[:1500] + "..." if len(text) > 1500 else text, height=300)

        embed_model = load_embedding_model()
        chroma_client = load_chroma_client()
        chunks = chunk_text(text)
        collection = create_vector_store(chunks, embed_model, chroma_client, name=f"pdf_{doc_id}")

        st.subheader("💬 Ask Something")
        question = st.text_input("Your Question:")
        if question:
            with st.spinner("Thinking..."):
                matches = query_chunks(question, embed_model, collection)
                context = "\n\n".join(matches)
                answer = answer_with_llm(question, context, model=model_choice)
            st.success(answer)
            with st.expander("🔍 Source Context"):
                st.markdown(context)

if __name__ == "__main__":
    main()
