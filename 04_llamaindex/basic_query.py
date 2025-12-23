import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Document

# Load environment variables
load_dotenv()

def run_llamaindex_basic():
    # 1. Create some sample documents
    documents = [
        Document(text="LlamaIndex is a data framework for LLM applications."),
        Document(text="It provides tools for data ingestion, indexing, and querying."),
        Document(text="LlamaIndex was formerly known as GPT Index."),
    ]

    # 2. Build an index from the documents
    # By default, this uses OpenAI (requires OPENAI_API_KEY)
    print("--- Building LlamaIndex ---")
    index = VectorStoreIndex.from_documents(documents)

    # 3. Create a query engine
    query_engine = index.as_query_engine()

    # 4. Query the index
    query = "What is LlamaIndex?"
    print(f"--- Querying LlamaIndex for: '{query}' ---")
    response = query_engine.query(query)
    print(f"Response: {response}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_llamaindex_basic()
