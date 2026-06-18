import os
import pickle

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ======================================
# Configuration
# ======================================

VECTOR_FOLDER = "vector_store"

FAISS_PATH = os.path.join(VECTOR_FOLDER, "faiss_index.index")
CHUNKS_PATH = os.path.join(VECTOR_FOLDER, "chunks.pkl")

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# ======================================
# PDF Loader
# ======================================

def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ======================================
# Chunking
# ======================================

def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    return chunks


# ======================================
# Create Vector Store
# ======================================

def create_vector_store(chunks):

    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])

    index.add(embeddings)

    return index, chunks


# ======================================
# Save Vector Store
# ======================================

def save_vector_store(index, chunks):

    os.makedirs(VECTOR_FOLDER, exist_ok=True)

    faiss.write_index(index, FAISS_PATH)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("✅ Vector Store Saved Successfully!")


# ======================================
# Load Vector Store
# ======================================

def load_vector_store():

    if not os.path.exists(FAISS_PATH):
        return None, None

    index = faiss.read_index(FAISS_PATH)

    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


# ======================================
# Search
# ======================================

def search_documents(query, index, chunks, top_k=3):

    query_embedding = embedding_model.encode(query)

    query_embedding = np.array([query_embedding]).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for i in indices[0]:
        results.append(chunks[i])

    return results


# ======================================
# Gemini
# ======================================

def generate_answer(query, context_chunks):

    if api_key is None:
        return "Google API Key not found."

    context = "\n\n".join(context_chunks)

    prompt = f"""
You are an AI assistant.

Answer ONLY using the provided context.

If the answer is not available, reply:

I couldn't find the answer in the uploaded PDF.

Context:
{context}

Question:
{query}

Answer:
"""

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# ======================================
# Main Chat Function
# ======================================

def ask_pdf(question):

    index, chunks = load_vector_store()

    if index is None:
        return "Vector database not found."

    context = search_documents(
        question,
        index,
        chunks
    )

    answer = generate_answer(
        question,
        context
    )

    return answer


# ======================================
# Build Vector Store
# ======================================

def build_vector_database(pdf_path):

    text = load_pdf(pdf_path)

    chunks = split_text(text)

    index, chunks = create_vector_store(chunks)

    save_vector_store(index, chunks)

    print("✅ Vector Database Ready!")