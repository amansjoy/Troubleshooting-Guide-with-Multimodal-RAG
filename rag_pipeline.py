from config import TOPICS, TOP_K, TEMPERATURE, AZURE_DEPLOYMENT_EMBED, AZURE_DEPLOYMENT_LLM, AZURE_API_VERSION
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from utils import parse_clarification_response, extract_section_filter, CLARIFICATION_PROMPT, RETRIEVAL_PROMPT
from config import CHROMA_DB_PATH
import base64
import os
import re

# Embeddings (Azure with fallback)
embeddings = AzureOpenAIEmbeddings(
    azure_deployment=AZURE_DEPLOYMENT_EMBED,
    openai_api_version=AZURE_API_VERSION
)
try:
    test_emb = embeddings.embed_query("test")
except:
    embeddings = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

llm = AzureChatOpenAI(
    azure_deployment=AZURE_DEPLOYMENT_LLM,
    openai_api_version=AZURE_API_VERSION,
    temperature=TEMPERATURE
)

chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)


def build_vector_store(chunks):
    collection = chroma_client.get_or_create_collection(
        name="owners_manual",
        metadata={"hnsw:space": "cosine"}
    )

    for i, chunk in enumerate(chunks):
        # Azure embeddings return a single vector → wrap in list for Chroma
        emb = embeddings.embed_query(chunk["text"])
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[emb],                 # <-- list
            metadatas=[{
                "text": chunk["text"],
                "page": chunk["page"],
                "section": chunk["section"],
                "image_path": chunk["image_path"]
            }]
        )
    collection.persist()
    print(f"Stored {collection.count()} documents in Chroma")
    return collection


def process_query(query):
    """Clarification with fallback."""
    try:
        full_prompt = CLARIFICATION_PROMPT + f"\nQuery: {query}"
        clarification = llm.invoke(full_prompt).content
        clarif_json = parse_clarification_response(clarification)

        if clarif_json["is_simple"]:
            return {"type": "clarify", "suggestion": clarif_json["suggestion"]}
    except Exception as e:
        print(f"Clarification failed: {e}. Direct query.")

    return {"type": "direct", "query": query}


def retrieve_chunks(collection, query, top_k=TOP_K):
    """RAG retrieval."""
    section_match = re.search(r'(\d+\.?\d*\.?\d*)?\s*(.*)', query)
    where = {"section": {"$eq": section_match.group(2).strip()}} if section_match else None

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["metadatas", "documents", "distances"],
        where=where
    )

    # Rerank by distance
    if "distances" in results and results["metadatas"]:
        combined = list(zip(results["metadatas"][0], results["distances"][0]))
        combined.sort(key=lambda x: x[1])
        results["metadatas"] = [[c[0] for c in combined]]

    return results


def describe_image(llm, img_path):
    """Vision desc."""
    if not os.path.exists(img_path):
        return "Image not found."
    with open(img_path, "rb") as f:
        img_data = base64.b64encode(f.read()).decode()
    desc_prompt = f"Describe this Owners manual image: data:image/png;base64,{img_data}"
    try:
        return llm.invoke(desc_prompt).content
    except:
        return "Description failed."


def flatten_metadata(raw_metadatas):
    """Flatten."""
    metadatas = []
    if isinstance(raw_metadatas, list):
        for item in raw_metadatas:
            if isinstance(item, list):
                metadatas.extend(flatten_metadata(item))
            elif isinstance(item, dict):
                metadatas.append(item)
    return metadatas


def generate_multimodal_response(query, results):
    """Multimodal RAG: Text → Image → Text → Image."""
    metadatas = flatten_metadata(results.get("metadatas", [[]])[0] if results.get("metadatas") else [])
    if not metadatas:
        return "No relevant info found. Try rephrasing."

    context = "\n".join([m.get("text", "") for m in metadatas])

    summary_prompt = RETRIEVAL_PROMPT.format(context=context, query=query)
    summary = llm.invoke(summary_prompt).content

    response = f"**Summary:** {summary}\n\n"

    # Group by page for sequence
    pages = {}
    for m in metadatas:
        page = m.get("page", 0)
        if page not in pages:
            pages[page] = {"text": [], "images": []}
        pages[page]["text"].append(m.get("text", ""))
        if m.get("image_path"):
            pages[page]["images"].append(m["image_path"])

    for page in sorted(pages.keys()):
        p_data = pages[page]
        response += f"**Page {page} Details:**\n"
        response += "\n".join(p_data["text"]) + "\n"

        for img_path in p_data["images"]:
            desc = describe_image(llm, img_path)
            response += f"**Image (Page {page}):** {desc}\n\n"

    response += "**Additional Details:** Refer to sections in context."
    return response