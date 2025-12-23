import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

# 1. Prepare sample data
texts = [
    "The iPhone 15 Pro features a titanium design and the A17 Pro chip.",
    "The Samsung Galaxy S23 Ultra has a 200MP camera and an S Pen.",
    "Apple's latest smartphone is the iPhone 15, which uses USB-C.",
    "The Google Pixel 8 Pro introduces new AI photo editing features.",
    "Titanium is a chemical element with the symbol Ti and atomic number 22."
]

# 2. Initialize Vector Store (Semantic Search)
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(texts, embeddings)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3. Initialize BM25 (Keyword Search)
keyword_retriever = BM25Retriever.from_texts(texts)
keyword_retriever.k = 2

# 4. Create Ensemble Retriever (Hybrid Search)
# EnsembleRetriever uses Reciprocal Rank Fusion (RRF) by default
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    weights=[0.5, 0.5]
)

# 5. Build the RAG Chain
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": hybrid_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def run_hybrid_example():
    print("\n--- Hybrid Search Example ---")
    
    # Query 1: Semantic (Vector search should handle this well)
    query1 = "What are the features of the latest Apple phone?"
    print(f"\nQuery 1 (Semantic): {query1}")
    print(f"Response: {chain.invoke(query1)}")
    
    # Query 2: Keyword-heavy (BM25 helps with specific terms like 'Titanium')
    # Note: Vector search might get confused with the chemical element 'Titanium'
    query2 = "Which phone has a titanium design?"
    print(f"\nQuery 2 (Keyword): {query2}")
    print(f"Response: {chain.invoke(query2)}")

if __name__ == "__main__":
    run_hybrid_example()
