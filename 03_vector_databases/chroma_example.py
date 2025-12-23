import chromadb
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def run_chroma_example():
    # Initialize Chroma client
    # Using PersistentClient to save data to disk
    client = chromadb.PersistentClient(path="./chroma_db")

    # Use OpenAI embedding function (requires API key)
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small"
    )

    # Create or get a collection
    collection = client.get_or_create_collection(
        name="my_collection",
        embedding_function=openai_ef
    )

    # Add documents to the collection
    print("--- Adding documents to ChromaDB ---")
    collection.add(
        documents=[
            "LangChain is a framework for building applications with LLMs.",
            "ChromaDB is an open-source vector database.",
            "RAG stands for Retrieval-Augmented Generation.",
            "Agents use tools to interact with the world."
        ],
        metadatas=[
            {"source": "langchain_docs"},
            {"source": "chroma_docs"},
            {"source": "rag_info"},
            {"source": "agent_info"}
        ],
        ids=["id1", "id2", "id3", "id4"]
    )

    # Query the collection
    print("--- Querying ChromaDB ---")
    results = collection.query(
        query_texts=["What is LangChain?"],
        n_results=1
    )

    print(f"Query: What is LangChain?")
    print(f"Result: {results['documents'][0][0]}")
    print(f"Metadata: {results['metadatas'][0][0]}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_chroma_example()
