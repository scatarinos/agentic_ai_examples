import os
from typing import List, TypedDict, Literal
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

# Load environment variables
load_dotenv()

# 1. Define the Graph State
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    generation: str
    documents: List[Document]
    run_web_search: str # "yes" or "no"

# 2. Setup Vector Store (Same as Self-RAG)
def get_retriever():
    texts = [
        "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        "Corrective RAG (CRAG) is a RAG strategy that incorporates self-correction and web search.",
        "ChromaDB is an open-source embedding database.",
        "The capital of France is Paris.",
    ]
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        collection_name="crag-demo"
    )
    return vectorstore.as_retriever()

# 3. Define LLM and Grading Logic
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- Document Grader ---
class GradeDocuments(TypedDict):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"]

doc_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a grader assessing relevance of a retrieved document to a user question. \n"
               "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
               "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."),
    ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")
])
doc_grader = doc_grader_prompt | llm.with_structured_output(GradeDocuments)

# --- Generator ---
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. \n"
               "If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise."),
    ("human", "Question: {question} \n\n Context: {context} \n\n Answer:")
])
rag_chain = rag_prompt | llm | StrOutputParser()

# 4. Define Nodes
def retrieve(state: GraphState):
    print("--- RETRIEVE ---")
    question = state["question"]
    documents = get_retriever().invoke(question)
    return {"documents": documents, "question": question}

def generate(state: GraphState):
    print("--- GENERATE ---")
    question = state["question"]
    documents = state["documents"]
    context = "\n\n".join([doc.page_content for doc in documents])
    generation = rag_chain.invoke({"context": context, "question": question})
    return {"generation": generation}

def grade_documents(state: GraphState):
    print("--- CHECK DOCUMENT RELEVANCE TO QUESTION ---")
    question = state["question"]
    documents = state["documents"]
    
    relevant_docs = []
    run_web_search = "no"
    for d in documents:
        score = doc_grader.invoke({"question": question, "document": d.page_content})
        if score["binary_score"] == "yes":
            print("--- GRADE: DOCUMENT RELEVANT ---")
            relevant_docs.append(d)
        else:
            print("--- GRADE: DOCUMENT NOT RELEVANT ---")
            continue
    
    if not relevant_docs:
        print("--- DECISION: ALL DOCUMENTS ARE IRRELEVANT, WILL RUN WEB SEARCH ---")
        run_web_search = "yes"
        
    return {"documents": relevant_docs, "question": question, "run_web_search": run_web_search}

def web_search(state: GraphState):
    print("--- WEB SEARCH ---")
    question = state["question"]
    documents = state["documents"]

    # Mock web search result
    web_results = f"Web search results for '{question}': This is a mock result from a simulated web search tool."
    web_doc = Document(page_content=web_results, metadata={"source": "web_search"})
    
    if documents:
        documents.append(web_doc)
    else:
        documents = [web_doc]
        
    return {"documents": documents, "question": question}

# 5. Define Conditional Edges
def decide_to_generate(state: GraphState):
    print("--- DECIDE TO GENERATE ---")
    if state["run_web_search"] == "yes":
        print("--- DECISION: RUN WEB SEARCH ---")
        return "web_search"
    else:
        print("--- DECISION: GENERATE ---")
        return "generate"

# 6. Build Graph
workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("web_search", web_search)

# Build Edges
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "web_search": "web_search",
        "generate": "generate",
    },
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()

# 7. Run Example
def run_crag(query: str):
    print(f"\n--- Running Corrective RAG (CRAG) for: '{query}' ---")
    inputs = {"question": query}
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Node '{key}' finished.")
    
    # Final result
    final_state = app.invoke(inputs)
    print("\n--- FINAL ANSWER ---")
    print(final_state["generation"])

if __name__ == "__main__":
    # Test 1: Relevant question (exists in vector store)
    run_crag("What is LangGraph?")
    
    # Test 2: Irrelevant question (triggers web search fallback)
    run_crag("What is the current price of Bitcoin?")
