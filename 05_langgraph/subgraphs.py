import os
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

# --- 1. Define the Subgraph (The "Research Specialist") ---

class SubgraphState(TypedDict):
    # Subgraph has its own internal state
    topic: str
    findings: List[str]

def research_node(state: SubgraphState):
    print(f"--- Subgraph: Researching '{state['topic']}' ---")
    # Mock research findings
    return {"findings": [f"Finding 1 about {state['topic']}", f"Finding 2 about {state['topic']}"]}

sub_workflow = StateGraph(SubgraphState)
sub_workflow.add_node("research", research_node)
sub_workflow.set_entry_point("research")
sub_workflow.add_edge("research", END)

# Compile the subgraph
research_subgraph = sub_workflow.compile()

# --- 2. Define the Main Graph (The "Orchestrator") ---

class MainState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    research_topic: str
    final_report: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def orchestrator_node(state: MainState):
    print("--- Main Graph: Orchestrator deciding next steps ---")
    # If we don't have a research topic yet, we ask the LLM to extract one
    if not state.get("research_topic"):
        last_message = state["messages"][-1].content
        response = llm.invoke(f"Extract the main research topic from this message: {last_message}. Return only the topic name.")
        return {"research_topic": response.content}
    return {}

def call_research_subgraph(state: MainState):
    print("--- Main Graph: Calling Research Subgraph ---")
    # We map MainState -> SubgraphState
    # The subgraph returns SubgraphState, which we then map back to MainState
    subgraph_input = {"topic": state["research_topic"]}
    result = research_subgraph.invoke(subgraph_input)
    
    # Map back: Subgraph findings -> MainState final_report
    report = f"Research Report on {state['research_topic']}:\n" + "\n".join(result["findings"])
    return {"final_report": report}

def final_answer_node(state: MainState):
    print("--- Main Graph: Generating final answer ---")
    return {"messages": [AIMessage(content=f"Here is what I found:\n\n{state['final_report']}")]}

# Build the Main Graph
workflow = StateGraph(MainState)
workflow.add_node("orchestrator", orchestrator_node)
workflow.add_node("research_subgraph", call_research_subgraph)
workflow.add_node("final_answer", final_answer_node)

workflow.set_entry_point("orchestrator")
workflow.add_edge("orchestrator", "research_subgraph")
workflow.add_edge("research_subgraph", "final_answer")
workflow.add_edge("final_answer", END)

# Compile the Main Graph
app = workflow.compile()

def run_subgraph_example():
    print("\n--- Running Subgraphs Example ---")
    inputs = {"messages": [HumanMessage(content="I want to know more about Quantum Computing.")]}
    
    for output in app.stream(inputs, stream_mode="values"):
        if "messages" in output:
            last_msg = output["messages"][-1]
            if isinstance(last_msg, AIMessage):
                print(f"\nAssistant: {last_msg.content}")

if __name__ == "__main__":
    run_subgraph_example()
