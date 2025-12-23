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
    steps: List[str]

# 2. Setup Vector Store (Mock data for demonstration)
def get_retriever():
    texts = [
        "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        "Self-RAG is a strategy for RAG that incorporates self-correction and grading.",
        "ChromaDB is an open-source embedding database.",
        "The capital of France is Paris.",
    ]
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        collection_name="self-rag-demo"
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

# --- Hallucination Grader ---
class GradeHallucinations(TypedDict):
    """Binary score for hallucination check in generation."""
    binary_score: Literal["yes", "no"]

hallucination_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n"
               "Give a binary score 'yes' or 'no'. 'yes' means that the answer is grounded in / supported by the set of facts."),
    ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}")
])
hallucination_grader = hallucination_grader_prompt | llm.with_structured_output(GradeHallucinations)

# --- Answer Grader ---
class GradeAnswer(TypedDict):
    """Binary score to assess if answer addresses question."""
    binary_score: Literal["yes", "no"]

answer_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a grader assessing whether an answer addresses / resolves a user question. \n"
               "Give a binary score 'yes' or 'no'. 'yes' means that the answer resolves the question."),
    ("human", "User question: \n\n {question} \n\n LLM generation: {generation}")
])
answer_grader = answer_grader_prompt | llm.with_structured_output(GradeAnswer)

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
    return {"documents": documents, "question": question, "steps": ["retrieve"]}

def generate(state: GraphState):
    print("--- GENERATE ---")
    question = state["question"]
    documents = state["documents"]
    context = "\n\n".join([doc.page_content for doc in documents])
    generation = rag_chain.invoke({"context": context, "question": question})
    return {"generation": generation, "steps": state["steps"] + ["generate"]}

def grade_documents(state: GraphState):
    print("--- CHECK DOCUMENT RELEVANCE TO QUESTION ---")
    question = state["question"]
    documents = state["documents"]
    
    relevant_docs = []
    for d in documents:
        score = doc_grader.invoke({"question": question, "document": d.page_content})
        if score["binary_score"] == "yes":
            print("--- GRADE: DOCUMENT RELEVANT ---")
            relevant_docs.append(d)
        else:
            print("--- GRADE: DOCUMENT NOT RELEVANT ---")
            continue
    return {"documents": relevant_docs, "question": question, "steps": state["steps"] + ["grade_documents"]}

# 5. Define Conditional Edges
def decide_to_generate(state: GraphState):
    print("--- DECIDE TO GENERATE ---")
    if not state["documents"]:
        print("--- DECISION: ALL DOCUMENTS ARE IRRELEVANT, ENDING ---")
        return "end"
    else:
        print("--- DECISION: GENERATE ---")
        return "generate"

def grade_generation_v_documents_and_question(state: GraphState):
    print("--- CHECK HALLUCINATIONS ---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    score = hallucination_grader.invoke({"documents": documents, "generation": generation})
    if score["binary_score"] == "yes":
        print("--- DECISION: GENERATION IS GROUNDED IN DOCUMENTS ---")
        print("--- GRADE ANSWER vs QUESTION ---")
        score = answer_grader.invoke({"question": question, "generation": generation})
        if score["binary_score"] == "yes":
            print("--- DECISION: GENERATION ADDRESSES QUESTION ---")
            return "useful"
        else:
            print("--- DECISION: GENERATION DOES NOT ADDRESS QUESTION ---")
            return "not useful"
    else:
        print("--- DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRYING ---")
        return "not supported"

# 6. Build Graph
workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)

# Build Edges
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "end": END,
        "generate": "generate",
    },
)
workflow.add_conditional_edges(
    "generate",
    grade_generation_v_documents_and_question,
    {
        "not supported": "generate",
        "useful": END,
        "not useful": END, # In a full implementation, we might re-retrieve or web search
    },
)

# Compile
app = workflow.compile()

# 7. Run Example
def run_self_rag(query: str):
    print(f"\n--- Running Self-RAG for: '{query}' ---")
    inputs = {"question": query}
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Node '{key}' finished.")
    
    # Final result
    final_state = app.invoke(inputs)
    print("\n--- FINAL ANSWER ---")
    if "generation" in final_state:
        print(final_state["generation"])
    else:
        print("No relevant documents found to generate an answer.")

if __name__ == "__main__":
    # Test 1: Relevant question
    run_self_rag("What is LangGraph?")
    
    # Test 2: Irrelevant question (should end early or fail grading)
    # run_self_rag("How do I bake a cake?")
