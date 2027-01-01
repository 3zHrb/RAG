import requests
import numpy as np
from pathlib import Path

Ollama = "http://localhost:11434"
Embed_Model = "nomic-embed-text"
Chat_Model = "qwen3:4b-instruct"



def parse_Files():

    cwd = Path.cwd()

    Policies_Files_Path = list(Path(f"{cwd}/Policies").glob("*md"))

    return Policies_Files_Path





def read_Files(files):

    for file in files:
        with open(file, "r") as f:
            print(f.read())



files_path = parse_Files()
file_content = read_Files(files_path)


