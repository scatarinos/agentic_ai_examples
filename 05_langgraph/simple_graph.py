import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# 1. Define the state of the graph
class State(TypedDict):
    message: str
    count: int

# 2. Define the nodes
def node_1(state: State):
    print("--- Node 1 ---")
    return {"message": state["message"] + " -> Node 1", "count": state["count"] + 1}

def node_2(state: State):
    print("--- Node 2 ---")
    return {"message": state["message"] + " -> Node 2", "count": state["count"] + 1}

def run_simple_graph():
    # 3. Create the graph
    workflow = StateGraph(State)

    # 4. Add nodes
    workflow.add_node("node_1", node_1)
    workflow.add_node("node_2", node_2)

    # 5. Define edges
    workflow.set_entry_point("node_1")
    workflow.add_edge("node_1", "node_2")
    workflow.add_edge("node_2", END)

    # 6. Compile the graph
    app = workflow.compile()

    # 7. Run the graph
    print("--- Running LangGraph ---")
    initial_state = {"message": "Start", "count": 0}
    final_state = app.invoke(initial_state)
    
    print(f"Final Message: {final_state['message']}")
    print(f"Final Count: {final_state['count']}")

if __name__ == "__main__":
    run_simple_graph()
