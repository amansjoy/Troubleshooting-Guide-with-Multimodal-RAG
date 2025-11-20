# utils/embedding.py
from langchain_openai import AzureOpenAIEmbeddings  # Fixed: Azure-specific
from chromadb import PersistentClient
from chromadb.config import Settings
from typing import List, Dict
import os

def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_DEPLOYMENT_EMBED"),
    )

def get_client(persist_dir: str):
    settings = Settings(anonymized_telemetry=False)
    return PersistentClient(path=persist_dir, settings=settings)

def embed_and_store(chunks: List[Dict], persist_dir: str, collection_name: str):
    embeddings = get_embeddings()
    client = get_client(persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    for idx, chunk in enumerate(chunks):
        vector = embeddings.embed_query(chunk["text"])
        metadata = {
            "text": str(chunk["text"]),
            "page": int(chunk["page"]),
            "section": str(chunk["section"] or "Unknown"),
            "image_path": str(chunk["image_path"] or "")
        }
        collection.add(
            ids=[f"chunk_{idx}"],
            embeddings=[vector],
            metadatas=[metadata]
        )