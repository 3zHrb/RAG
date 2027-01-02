import requests
import numpy as np
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

POLICIES_DIR = Path(__file__).resolve().parent / "Policies"

docs_embdded = False

# get list of all policy file paths
def get_policy_files() -> list[Path]:

    policy_file_paths = POLICIES_DIR.glob("*.md")

    return policy_file_paths


# reading all the content of the policy files along with their file names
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

# chunking all the contents from the files we got from read_files()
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
        

# creating embedding model to embed doc's chunks and user question (text) -> (Vector) based meaning
def create_embeddings(texts: list[str]) -> np.ndarray:
    global docs_embdded
    try:
        r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model":EMBED_MODEL, "input":texts}, timeout=60)
        docs_embdded = True
        return np.array(r.json()["embeddings"])
    except Exception as e:
        r.raise_for_status()
        print(f"error inside create_embeddings(), the reason is: {e}")

# connecting to a local ollama LLM to give it the chunks and user questions and generate an answer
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

# this function will find the cosin similarity between the user question and 
# the doc's chunks and getting the top k ones indexes
def retrieve(question_embd: np.ndarray, chunks_embd: np.ndarray, k:int = 3) -> np.ndarray:

    question_embd = question_embd[0]

    dot_product = (chunks_embd @ question_embd)
    question_embd_magnitude = np.linalg.norm(question_embd)
    chunk_embed_magnitude = np.linalg.norm(chunks_embd, axis=1)

    scors = (dot_product) / (question_embd_magnitude * chunk_embed_magnitude)
    top_k_scores_indexes = np.argsort(scors)[::-1][:k]

    return top_k_scores_indexes

# main is the function that will do the whole pipleline:
# indexing ones: (read files, chunking, turn them into vectors/embeddings)
# retrieveing for every user question: (turn user question into vectors/embeddings,
# find similarity between user question and doc's chunks,
# and send them to the llm to get the best response for the user question)
def main():

    files_path = get_policy_files()
    file_contents = read_files(files_path)
    chunks = create_chunks(file_contents)

    chunks_content = [chunk["chunk"] for chunk in chunks]

    chunks_embeddings = create_embeddings(chunks_content)


    # user_question1 = "what are the refund options for a damaged product"
    # user_question2 = "what are the cases when training expenses will need approval"
    #user_question3 = "Who won the 2022 FIFA World Cup?"
    while True:

        userQuestion = input("Ask: ")
        user_question_embeddings = create_embeddings(userQuestion)

        top_k_smiliarity_indexes = retrieve(user_question_embeddings, chunks_embeddings)


        top_k_chunks= [
            chunks[index]
            for index in top_k_smiliarity_indexes
            ]

        prompt = f"""
        your goal is to answer a customer question from the policies chunks, your answer should include a breif answer
        with the chunk you answered from and the source of that chunk.
        if you don't know (the question's answer is not from any of the chunks), just answer: I don't know

        policies chunks: {top_k_chunks}
        customer question: {userQuestion}
        """

        llm_answer = llm(prompt=prompt)
        print("\n")
        print("-----------------------------------------------------------------------------------------------")
        print(f"** LLM **: {llm_answer}")
        print("-----------------------------------------------------------------------------------------------")
        print("\n")


if __name__ == "__main__":

    main()









