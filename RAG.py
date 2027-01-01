import requests
import numpy as np
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

POLICIES_DIR = Path(__file__).resolve().parent / "Policies"


def get_policy_files() -> list[str]:

    policy_file_paths = POLICIES_DIR.glob("*.md")

    return policy_file_paths


def read_files(files: list[Path]) -> list[dict[str, str]]:

    documents = []

    for file in files:
        with open(file, "r") as f:
            source = file.name
            content = f.read()
            
            documents.append(
                {
                    "source": source,
                    "content": content
                }
            )
    
    return documents


def create_chunks(files_contents: list[dict[str, str]], size: int = 120, overlap:int = 20) -> list[dict[str, str]]:

    chunks = []

    step = size - overlap

    for f_content in files_contents:
        words = f_content["content"].split()

        chunks.extend(
            {"source":f_content["source"], "chunk" : " ".join(words[i:i+size])}
            for i in range(0, len(words), step)
            if len(words) - i > overlap or i == 0
        )
        
    return chunks
        


def create_embeddings(texts: list[str]) -> np.ndarray:
    try:
        r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model":EMBED_MODEL, "input":texts}, timeout=60)
        return np.array(r.json()["embeddings"])
    except Exception as e:
        print(f"error inside create_embeddings(), the reason is: {e}")


def llm(prompt: str) -> str:
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json={"model": CHAT_MODEL,
                                                        "stream": False,
                                                        "messages": [{"role": "user",
                                                                        "content": prompt}]},
                                                                        timeout=60)
        return r.json()["message"]["content"]
    except Exception as e:
        print(f"error inside llm(), the reason is: {e}")


files_path = get_policy_files()
file_contents = read_files(files_path)
# chunks = create_chunks(file_contents)
# for index, chunk in  enumerate(chunks):
#     print(f"============ {index} =============")
#     print(chunk)

print(llm("what is the capital of USA?"))






