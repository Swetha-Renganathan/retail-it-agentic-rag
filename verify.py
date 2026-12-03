import chromadb
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import StateGraph

# Verify ChromaDB
client = chromadb.EphemeralClient()
collection = client.get_or_create_collection("retail_it_test")
collection.add(documents=["Error 44: Scale calibration required."], ids=["err_44"])
print("ChromaDB OK:", collection.query(query_texts=["Error 44"], n_results=1)["documents"])

# Verify Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector = embeddings.embed_query("gateway timeout")
print("Embeddings OK (dimensions):", len(vector))

# Verify LLM
llm = ChatOllama(model="qwen2.5:7b", temperaturecd =0)
print("LLM OK:", llm.invoke("Reply with the single word: READY").content)
