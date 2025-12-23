import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

def run_simple_rag():
    # 1. Setup LLM and Embeddings
    llm = ChatOpenAI(model="gpt-4o-mini")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 2. Create a vector store and add some documents
    print("--- Initializing Vector Store ---")
    texts = [
        "The capital of France is Paris.",
        "The capital of Germany is Berlin.",
        "The capital of Italy is Rome.",
        "The capital of Spain is Madrid.",
        "The capital of Portugal is Lisbon."
    ]
    
    # We'll use an in-memory Chroma for this example
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        collection_name="capitals_collection"
    )

    # 3. Define the retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

    # 4. Define the prompt template
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # 5. Create the RAG chain
    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 6. Run the chain
    question = "What is the capital of Portugal?"
    print(f"--- Running RAG for: '{question}' ---")
    response = rag_chain.invoke(question)
    print(f"Response: {response}")

    # 7. Run an out of context question
    question = "What is the capital of China?"
    print(f"--- Running RAG for: '{question}' ---")
    response = rag_chain.invoke(question)
    print(f"Response: {response}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_simple_rag()
