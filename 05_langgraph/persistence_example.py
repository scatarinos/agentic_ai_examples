import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

# 1. Define the State
class State(TypedDict):
    # add_messages is a reducer that appends new messages to the existing list
    messages: Annotated[list[BaseMessage], add_messages]

# 2. Define the Node
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# 3. Build the Graph
workflow = StateGraph(State)
workflow.add_node("chatbot", chatbot)
workflow.set_entry_point("chatbot")
workflow.add_edge("chatbot", END)

# 4. Add Persistence
# MemorySaver is an in-memory checkpointer. 
# In a real app, you might use a database-backed checkpointer (e.g., SqliteSaver).
memory = MemorySaver()

# Compile the graph with the checkpointer
app = workflow.compile(checkpointer=memory)

def run_conversation(thread_id: str, user_input: str):
    print(f"\n--- Session for Thread ID: {thread_id} ---")
    config = {"configurable": {"thread_id": thread_id}}
    
    # We pass the config to every call to maintain the state
    events = app.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        stream_mode="values"
    )
    
    for event in events:
        if "messages" in event:
            last_message = event["messages"][-1]
            if isinstance(last_message, AIMessage):
                print(f"Assistant: {last_message.content}")

if __name__ == "__main__":
    # Test 1: Start a conversation in Thread A
    run_conversation("thread_1", "Hi! My name is Sergio.")
    
    # Test 2: Start a DIFFERENT conversation in Thread B
    run_conversation("thread_2", "Hi! I'm interested in learning about AI.")
    
    # Test 3: Resume conversation in Thread A
    # The agent should remember the name "Sergio"
    run_conversation("thread_1", "Do you remember my name?")
    
    # Test 4: Resume conversation in Thread B
    # The agent should NOT know about Sergio here
    run_conversation("thread_2", "What was I asking about?")
