# utils/response_generator.py
import os
import base64
from PIL import Image
import numpy as np
from langchain_openai import AzureChatOpenAI

def ascii_art(img_path, width=80):
    try:
        abs_path = os.path.abspath(img_path)
        if not os.path.exists(abs_path):
            return f"[IMAGE NOT FOUND: {abs_path}]"
        img = Image.open(abs_path).convert('L')
        h = int(img.height * width / img.width)
        img = img.resize((width, h))
        pixels = np.array(img)
        chars = ' .:-=+*#%@'
        ascii_img = '\n'.join(''.join(chars[pixel // (256 // len(chars))] for pixel in row) for row in pixels)
        return ascii_img
    except Exception as e:
        return f"[ASCII RENDER FAILED: {str(e)}]"

def get_llm():
    return AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_DEPLOYMENT_LLM"),
        temperature=0.1,
    )

clarify_prompt = """
You are a Tesla Model X manual assistant.
If the user query is short or ambiguous, suggest the exact section title from the TOC (e.g., Connectivity > Bluetooth (page 68)).
Return JSON: {"is_simple": true, "suggestion": "Did you mean \"Section Title\"? (page XX)"}
If clear, return {"is_simple": false}.
"""

def _needs_clarification(user_query: str) -> dict:
    llm = get_llm()
    resp = llm.invoke(clarify_prompt + f"\nUser: {user_query}").content
    import json
    try:
        return json.loads(resp)
    except:
        return {"is_simple": False}


def generate_response(user_query: str, retrieval_result: dict) -> str:
    llm = get_llm()
    metadatas = retrieval_result["metadatas"][0]
    context = "\n---\n".join([m["text"] for m in metadatas])

    image_section = ""
    for meta in metadatas:
        img_path = meta.get("image_path", "")
        if img_path and img_path != "":
            # LLM description
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            desc = llm.invoke(
                f"Describe this screenshot from the owners manual (keep it short):\n<img src=\"data:image/png;base64,{b64}\">"
            ).content
            image_section += f"**Image** ({os.path.basename(img_path)}): {desc}\n"
            # Render ASCII art (fixed)
            ascii_render = ascii_art(img_path)
            image_section += f"ASCII Render:\n{ascii_render}\n\n"

    prompt = f"""
You are a helpful Tesla Voice assistant. Answer using ONLY the provided context.
Structure:
1. **Summary** (1-2 sentences)
2. **Images** (if any)
3. **Step-by-step instructions** (numbered list)

Context:
{context}

User query: {user_query}
"""
    answer = llm.invoke(prompt).content.strip()
    final = answer
    if image_section:
        final += "\n\n**Images**\n" + image_section
    return final


def clarify_and_confirm(user_query: str) -> str:
    info = _needs_clarification(user_query)
    if info.get("is_simple"):
        return info["suggestion"]
    return None