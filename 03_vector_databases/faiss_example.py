import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Load environment variables
load_dotenv()

def run_faiss_example():
    # Initialize embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Sample texts
    texts = [
        "FAISS is a library for efficient similarity search and clustering of dense vectors.",
        "It was developed by Facebook AI Research.",
        "FAISS can handle billions of vectors.",
        "It is written in C++ with Python wrappers."
    ]

    # Create a FAISS index from texts
    print("--- Creating FAISS index ---")
    vectorstore = FAISS.from_texts(texts, embeddings)

    # Search the index
    query = "Who developed FAISS?"
    print(f"--- Searching FAISS for: '{query}' ---")
    docs = vectorstore.similarity_search(query, k=1)

    for doc in docs:
        print(f"Result: {doc.page_content}")

    # Save and load the index
    print("--- Saving and Loading FAISS index ---")
    vectorstore.save_local("faiss_index")
    new_vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    results = new_vectorstore.similarity_search("What can FAISS handle?", k=1)
    print(f"Loaded Result: {results[0].page_content}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_faiss_example()
