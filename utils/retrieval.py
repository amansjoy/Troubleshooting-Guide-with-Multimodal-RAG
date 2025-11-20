# utils/retrieval.py
from chromadb import PersistentClient
from chromadb.config import Settings
from langchain_openai import AzureOpenAIEmbeddings  # Fixed: Azure-specific
import os

def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_DEPLOYMENT_EMBED"),
    )

def retrieve_chunks(query: str, persist_dir: str, collection_name: str, top_k: int = 3):
    settings = Settings(anonymized_telemetry=False)
    client = PersistentClient(path=persist_dir, settings=settings)
    collection = client.get_collection(collection_name)
    embeddings = get_embeddings()
    query_vec = embeddings.embed_query(query)
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["metadatas", "distances"]
    )
    return results