# main.py
import os
from dotenv import load_dotenv

# Step 1: Load .env FIRST
project_root = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(project_root, ".env")
load_dotenv(dotenv_path=env_path)

# DEBUG: Confirm
print("Loaded .env from:", env_path)
print("API Key exists:", bool(os.getenv("AZURE_OPENAI_API_KEY")))
print("Endpoint:", os.getenv("AZURE_OPENAI_ENDPOINT"))

# Step 2: NOW import (after .env is loaded)
from utils.pdf_processor import extract_text_and_images
from utils.embedding import embed_and_store
from utils.retrieval import retrieve_chunks
from utils.response_generator import generate_response, clarify_and_confirm

PDF_PATH = "pdf/Owners_Manual.pdf"
CHROMA_DIR = "chroma_db"
COLLECTION = "tesla_manual"

def build_once():
    if os.path.isdir(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print("Vector DB exists – skipping ingestion.")
        return
    print("Processing PDF...")
    chunks = extract_text_and_images(PDF_PATH)
    embed_and_store(chunks, CHROMA_DIR, COLLECTION)
    print(f"Done! {len(chunks)} chunks stored.")

def chat_loop():

    print("\nTesla Owners Manual Chatbot ready! Type 'exit' to quit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() == "exit":
            break

        suggestion = clarify_and_confirm(user)
        if suggestion:
            confirm = input(f"Bot: {suggestion} (y/n)? ").strip().lower()
            if confirm != "y":
                continue
            user = suggestion.split("Section")[0].strip() + "?"

        results = retrieve_chunks(user, CHROMA_DIR, COLLECTION, top_k=3)
        answer = generate_response(user, results)
        print(f"\nBot: {answer}\n")

if __name__ == "__main__":
    build_once()
    chat_loop()