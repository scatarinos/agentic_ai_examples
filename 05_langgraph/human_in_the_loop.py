import os
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Load environment variables
load_dotenv()

# 1. Define a simple tool
@tool
def sensitive_action(query: str):
    """Performs a sensitive action that requires human approval."""
    return f"Sensitive action performed for: {query}"

tools = [sensitive_action]
tool_node = ToolNode(tools)

# 2. Define the State
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 3. Define the Nodes
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# 4. Build the Graph
workflow = StateGraph(State)
workflow.add_node("chatbot", chatbot)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("chatbot")

# Conditional edge to decide whether to call tools or end
def should_continue(state: State) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "end"

workflow.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "tools": "tools",
        "end": END,
    },
)
workflow.add_edge("tools", "chatbot")

# 5. Add Persistence and Interrupt
memory = MemorySaver()

# We use interrupt_before=["tools"] to pause BEFORE the tool node is executed
app = workflow.compile(checkpointer=memory, interrupt_before=["tools"])

def run_hitl_example():
    thread_id = "hitl_thread_1"
    config = {"configurable": {"thread_id": thread_id}}
    
    print("\n--- Starting HITL Example ---")
    user_input = "Please perform the sensitive action for 'Project X'."
    
    # Run the graph
    print(f"User: {user_input}")
    for event in app.stream({"messages": [HumanMessage(content=user_input)]}, config, stream_mode="values"):
        if "messages" in event:
            event["messages"][-1].pretty_print()

    # Check if the graph is interrupted
    snapshot = app.get_state(config)
    if snapshot.next:
        print("\n--- PAUSED: Graph is waiting for human approval before 'tools' node ---")
        print(f"Next node to execute: {snapshot.next}")
        
        # In a real app, you would wait for user input here
        approval = input("Do you approve this action? (yes/no): ")
        
        if approval.lower() == "yes":
            print("--- APPROVED: Resuming graph ---")
            # To resume, we just call stream/invoke with None as the input
            for event in app.stream(None, config, stream_mode="values"):
                if "messages" in event:
                    event["messages"][-1].pretty_print()
        else:
            print("--- REJECTED: Ending conversation ---")

if __name__ == "__main__":
    run_hitl_example()
