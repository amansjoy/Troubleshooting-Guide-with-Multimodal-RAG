import os
from dotenv import load_dotenv

load_dotenv()
from pathlib import Path

# Absolute path from project root
PROJECT_ROOT = Path(__file__).parent
CHROMA_DB_PATH = str(PROJECT_ROOT / "outputs" / "chroma_db")
IMAGE_DIR      = str(PROJECT_ROOT / "outputs" / "images")
# PDF_PATH = "../pdf/Troubleshooting Guide.pdf"
PDF_PATH = "../pdf/Owners_Manual.pdf"
# CHROMA_DB_PATH = "../outputs/chroma_db"
# IMAGE_DIR = "../outputs/images/"

# Azure Models
AZURE_DEPLOYMENT_LLM = os.getenv("AZURE_DEPLOYMENT_LLM", "gpt-4o")
AZURE_DEPLOYMENT_EMBED = os.getenv("AZURE_DEPLOYMENT_EMBED", "text-embedding-3-large")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

# RAG Params
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 10
TEMPERATURE = 0.1



# Prompts (modular)
CLARIFICATION_PROMPT = """
You are a TVS X manual assistant. For vague queries <3 words (e.g., 'bluetooth'), suggest: "Do you mean 'Connect to Bluetooth Devices'?"
Examples:
Query: bluetooth -> Suggest: Do you want to connect to Bluetooth devices? 
Query: sos -> Suggest: Do you want to raise SOS alert? 
If clear (>3 words), respond 'direct'.
Output JSON: {"is_simple": true/false, "suggestion": "text or null"}
"""

RETRIEVAL_PROMPT = """
Based on TVS manual context: {context}
Answer query: {query}
Structure: 
1. Summary text.
2. If images: List paths and describe (e.g., "Screenshot of Bluetooth pairing").
3. Detailed steps text.
Keep concise, reference sections.
"""