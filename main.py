import os
import PyPDF2
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

# =============================
#  SETUP
# =============================
# Option 1: Use environment variable (recommended)


# Option 2: Hardcode for testing (replace with your real key)
# api_key = "sk-your-api-key-here"

if not api_key:
    raise ValueError("❌ OPENAI_API_KEY not found. Set it via environment variable or hardcode it above.")

client = OpenAI(api_key=api_key)

# =============================
#  PDF READER
# =============================

def extract_text_from_pdf(pdf_path):
    """Extract all text from a PDF file."""
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

# =============================
#  TEXT CHUNKING
# =============================

def chunk_text(text, chunk_size=500):
    """Split text into smaller chunks for embeddings."""
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

# =============================
#  EMBEDDINGS + SIMILARITY
# =============================

def create_embeddings(chunks):
    """Create embeddings for each chunk using OpenAI model."""
    print("📦 Generating embeddings for PDF content...")
    embeddings = []
    for chunk in chunks:
        response = client.embeddings.create(
            input=chunk,
            model="text-embedding-3-small"  # lightweight and free-tier friendly
        )
        embeddings.append(response.data[0].embedding)
    return np.array(embeddings)

def retrieve_relevant_chunks(query, embeddings, chunks, top_k=3):
    """Find most relevant chunks for a given question."""
    query_embedding = client.embeddings.create(
        input=query, model="text-embedding-3-small"
    ).data[0].embedding

    similarities = cosine_similarity([query_embedding], embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]
    return "\n\n".join([chunks[i] for i in top_indices])

# =============================
#  QUESTION ANSWERING
# =============================

def answer_question(query, embeddings, chunks):
    """Use GPT model to answer user question."""
    context = retrieve_relevant_chunks(query, embeddings, chunks)
    prompt = f"""
You are a helpful assistant. Answer the question using only the information from this context.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # ✅ free/trial-compatible model
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()

# =============================
#  MAIN PROGRAM
# =============================

def main():
    pdf_path = "Oct_Bill.pdf"  # Put your PDF in this folder with this name

    if not os.path.exists(pdf_path):
        print(f"❌ PDF not found at {pdf_path}. Please add your file and retry.")
        return

    print("📄 Reading PDF...")
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print("⚠️ No text found — make sure it's not a scanned image PDF.")
        return

    print("🔍 Splitting into chunks...")
    chunks = chunk_text(text)

    embeddings = create_embeddings(chunks)
    print("✅ Chatbot is ready! Type your question (or 'exit' to quit)")

    while True:
        query = input("\nAsk: ")
        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        answer = answer_question(query, embeddings, chunks)
        print(f"\n💬 Answer: {answer}\n")

if __name__ == "__main__":
    main()
