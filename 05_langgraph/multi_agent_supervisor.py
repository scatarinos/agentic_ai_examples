import os
import functools
from typing import Annotated, Sequence, TypedDict, Literal
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# 1. Define the shared state
def reduce_messages(left: list, right: list) -> list:
    """Reducer for merging message lists."""
    return left + right

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], reduce_messages]
    next: str

# 2. Define specialized tools
@tool
def researcher_tool(query: str) -> str:
    """A tool for researching topics. Use this to get information."""
    return f"Research results for '{query}': LangGraph is a library for building stateful, multi-actor applications with LLMs."

@tool
def writer_tool(content: str) -> str:
    """A tool for writing and formatting content. Use this to polish text."""
    return f"Polished version of: {content}"

# 3. Initialize the LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 4. Create specialized worker agents using create_agent
# These agents handle their own tool execution loops
researcher_agent = create_agent(
    llm, 
    tools=[researcher_tool],
    system_prompt="You are a meticulous researcher. Use the researcher_tool to find information."
)

writer_agent = create_agent(
    llm, 
    tools=[writer_tool],
    system_prompt="You are a creative writer. Use the writer_tool to format and polish the information provided."
)

# 5. Define the nodes for the main graph
def researcher_node(state: AgentState):
    print("\n--- Researcher Node ---")
    # We pass the messages to the sub-agent
    result = researcher_agent.invoke({"messages": state["messages"]})
    # Log the response
    print(f"Researcher Response: {result['messages'][-1].content}")
    # We only return the new messages (the last one is the agent's response)
    return {"messages": [result["messages"][-1]]}

def writer_node(state: AgentState):
    print("\n--- Writer Node ---")
    result = writer_agent.invoke({"messages": state["messages"]})
    # Log the response
    print(f"Writer Response: {result['messages'][-1].content}")
    return {"messages": [result["messages"][-1]]}

# 6. Define the Supervisor Agent
members = ["Researcher", "Writer"]
system_prompt = (
    "You are a supervisor tasked with managing a conversation between the"
    " following workers: {members}. Given the following user request,"
    " respond with the worker to act next. Each worker will perform a"
    " task and respond with their results and status. When finished,"
    " respond with FINISH."
)

options = ["FINISH"] + members
class routeResponse(TypedDict):
    next: Literal["FINISH", "Researcher", "Writer"]

supervisor_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="messages"),
    (
        "system",
        "Given the conversation above, who should act next?"
        " Or should we FINISH? Select one of: {options}",
    ),
]).partial(options=str(options), members=", ".join(members))

supervisor_chain = supervisor_prompt | llm.with_structured_output(routeResponse)

def supervisor_node(state: AgentState):
    print("\n--- Supervisor Node ---")
    result = supervisor_chain.invoke(state)
    print(f"Supervisor Decision: Next worker -> {result['next']}")
    return {"next": result["next"]}

# 7. Build the main graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("Researcher", researcher_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("supervisor", supervisor_node)

# Define edges
for member in members:
    workflow.add_edge(member, "supervisor")

conditional_map = {k: k for k in members}
conditional_map["FINISH"] = END
workflow.add_conditional_edges("supervisor", lambda x: x["next"], conditional_map)

workflow.set_entry_point("supervisor")

# Compile the graph
app = workflow.compile()

def run_multi_agent_example():
    print("--- Running Multi-agent Supervisor Pattern ---")
    query = "Research what LangGraph is and then write a short summary about it."
    print(f"Query: {query}\n")
    
    # We use stream to see the steps
    for chunk in app.stream({"messages": [HumanMessage(content=query)]}):
        if "__end__" not in chunk:
            step_name = list(chunk.keys())[0]
            print(f"\n[Step: {step_name}]")
            # The chunk contains the updates from the node
            if "messages" in chunk[step_name]:
                for msg in chunk[step_name]["messages"]:
                    print(f"Message: {msg.content}")
            print("-" * 20)

if __name__ == "__main__":
    run_multi_agent_example()
