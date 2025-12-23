import os
import networkx as nx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# 1. Create a Knowledge Graph
# In a real GraphRAG system, this would be built from your documents
G = nx.Graph()

# Add nodes (Entities)
G.add_node("iPhone 15 Pro", type="Product")
G.add_node("A17 Pro", type="Component")
G.add_node("Apple", type="Company")
G.add_node("Titanium", type="Material")
G.add_node("USB-C", type="Standard")

# Add edges (Relationships)
G.add_edge("iPhone 15 Pro", "A17 Pro", relation="uses")
G.add_edge("iPhone 15 Pro", "Apple", relation="manufactured_by")
G.add_edge("iPhone 15 Pro", "Titanium", relation="made_of")
G.add_edge("iPhone 15 Pro", "USB-C", relation="features")
G.add_edge("A17 Pro", "Apple", relation="designed_by")

def get_graph_context(entity: str):
    """Retrieves related entities and their relationships from the graph."""
    if entity not in G:
        return f"No graph data found for {entity}."
    
    relationships = []
    for neighbor in G.neighbors(entity):
        relation = G[entity][neighbor]["relation"]
        relationships.append(f"{entity} {relation} {neighbor}")
    
    return "\n".join(relationships)

# 2. Build the Graph-Augmented RAG Chain
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

template = """You are an expert assistant. Use the provided graph context to answer the question.
If the graph context doesn't contain the answer, say you don't know.

Graph Context:
{graph_context}

Question: {question}

Answer:"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | llm | StrOutputParser()

def run_graph_rag_example():
    print("\n--- Simplified GraphRAG Example ---")
    
    # Query 1: Exploring relationships
    entity1 = "iPhone 15 Pro"
    print(f"\nQuerying about: {entity1}")
    graph_context = get_graph_context(entity1)
    print(f"Retrieved Graph Context:\n{graph_context}")
    
    response = chain.invoke({
        "graph_context": graph_context,
        "question": f"What are the key features and components of the {entity1}?"
    })
    print(f"\nResponse: {response}")
    
    # Query 2: Connecting the dots
    entity2 = "A17 Pro"
    print(f"\nQuerying about: {entity2}")
    graph_context = get_graph_context(entity2)
    print(f"Retrieved Graph Context:\n{graph_context}")
    
    response = chain.invoke({
        "graph_context": graph_context,
        "question": f"Who designed the {entity2} and what product uses it?"
    })
    print(f"\nResponse: {response}")

if __name__ == "__main__":
    run_graph_rag_example()
