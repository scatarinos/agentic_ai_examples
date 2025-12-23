import os
from typing import TypedDict, Annotated, List, Dict, Any
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# 1. Define Custom Reducer Functions

def reduce_list_dedup(left: List[str], right: List[str]) -> List[str]:
    """Merge two lists and remove duplicates."""
    if not left:
        left = []
    if not right:
        right = []
    # Combine and use set for deduplication, then back to list
    return list(set(left + right))

def reduce_dict_merge(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two dictionaries. If keys conflict, the new value (right) wins, 
    but we log the conflict."""
    if not left:
        left = {}
    if not right:
        right = {}
    
    merged = left.copy()
    for key, value in right.items():
        if key in merged:
            print(f"--- CONFLICT: Key '{key}' already exists. Overwriting '{merged[key]}' with '{value}' ---")
        merged[key] = value
    return merged

# 2. Define the State with Custom Reducers
class State(TypedDict):
    # Using Annotated to attach the reducer function to the field
    tags: Annotated[List[str], reduce_list_dedup]
    metadata: Annotated[Dict[str, Any], reduce_dict_merge]
    count: int # Default behavior: replace

# 3. Define Nodes
def node_a(state: State):
    print("--- Node A executing ---")
    return {
        "tags": ["ai", "langgraph"],
        "metadata": {"author": "Sergio", "version": "1.0"},
        "count": 1
    }

def node_b(state: State):
    print("--- Node B executing ---")
    return {
        "tags": ["python", "ai"], # "ai" is a duplicate
        "metadata": {"version": "1.1", "status": "active"}, # "version" conflict
        "count": 2 # Will replace 1
    }

# 4. Build the Graph
workflow = StateGraph(State)
workflow.add_node("node_a", node_a)
workflow.add_node("node_b", node_b)

workflow.set_entry_point("node_a")
workflow.add_edge("node_a", "node_b")
workflow.add_edge("node_b", END)

# Compile
app = workflow.compile()

def run_reducer_example():
    print("\n--- Running Custom Reducers Example ---")
    initial_state = {
        "tags": [],
        "metadata": {},
        "count": 0
    }
    
    final_state = app.invoke(initial_state)
    
    print("\n--- FINAL STATE ---")
    print(f"Tags (Deduplicated): {final_state['tags']}")
    print(f"Metadata (Merged with conflicts): {final_state['metadata']}")
    print(f"Count (Replaced): {final_state['count']}")

if __name__ == "__main__":
    run_reducer_example()
