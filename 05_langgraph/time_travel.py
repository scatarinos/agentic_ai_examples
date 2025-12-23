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
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

def run_time_travel_example():
    thread_id = "time_travel_thread"
    config = {"configurable": {"thread_id": thread_id}}
    
    print("\n--- Step 1: Initial Conversation ---")
    app.invoke({"messages": [HumanMessage(content="Hi, I'm Sergio. I love pizza.")]}, config)
    app.invoke({"messages": [HumanMessage(content="What is my name and what do I love?")]}, config)
    
    # Get the current state
    state = app.get_state(config)
    print(f"Current Answer: {state.values['messages'][-1].content}")

    print("\n--- Step 2: Viewing History ---")
    # List all checkpoints
    history = list(app.get_state_history(config))
    print(f"Found {len(history)} checkpoints in history.")
    
    # history[0] is the state AFTER the 2nd AI response
    # history[0] is the state AFTER the 2nd AI response
    # history[1] is the state BEFORE the 2nd AI response (after 2nd HumanMessage)
    # history[2] is the state AFTER the 1st AI response
    # history[3] is the state BEFORE the 1st AI response (after 1st HumanMessage)
    # history[4] is the initial state (empty)
    
    # Save the "pizza" checkpoint config to jump back later
    pizza_checkpoint_config = history[0].config
    print(f"Saved 'pizza' checkpoint: {pizza_checkpoint_config['configurable']['checkpoint_id']}")

    # Let's jump back to the very beginning
    target_checkpoint = history[-1] 
    print(f"Jumping back to the very beginning (initial state).")

    print("\n--- Step 3: Forking the Conversation ---")
    # We will start a new timeline from the beginning
    fork_config = app.update_state(
        target_checkpoint.config,
        {"messages": [HumanMessage(content="Hi, I'm Sergio and I love sushi.")]},
    )
    
    # Now ask the question in the NEW timeline
    print("Asking the question in the forked timeline...")
    events = app.stream(
        {"messages": [HumanMessage(content="What is my name and what do I love?")]},
        fork_config,
        stream_mode="values"
    )
    
    for event in events:
        if "messages" in event:
            last_msg = event["messages"][-1]
            if isinstance(last_msg, AIMessage):
                print(f"Forked Answer: {last_msg.content}")
                
    # Verify we can still jump back to the "pizza" timeline
    print("\n--- Step 4: Traveling back to the 'Pizza' Timeline ---")
    pizza_state = app.get_state(pizza_checkpoint_config)
    print(f"Pizza Timeline Answer: {pizza_state.values['messages'][-1].content}")
    
    # We can even resume from the pizza timeline!
    print("Resuming from the pizza timeline...")
    events = app.stream(
        {"messages": [HumanMessage(content="Wait, did I say sushi?")]},
        pizza_checkpoint_config,
        stream_mode="values"
    )
    for event in events:
        if "messages" in event:
            last_msg = event["messages"][-1]
            if isinstance(last_msg, AIMessage):
                print(f"Assistant: {last_msg.content}")

if __name__ == "__main__":
    run_time_travel_example()
