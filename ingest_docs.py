import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

DATA_DIR = "./data"
DB_DIR = "./retail_chroma_db"


def ingest():
    docs = []
    for filename in sorted(os.listdir(DATA_DIR)):
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.isfile(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            docs.append(Document(page_content=content, metadata={"source": filename}))

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="retail_it_kb",
        persist_directory=DB_DIR,
    )
    print(f"Successfully indexed {len(docs)} documents into {DB_DIR}.")


if __name__ == "__main__":
    ingest()
