import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, ToolMessage

# Load environment variables
load_dotenv()

# 1. Define custom tools
@tool
def get_weather(city: str) -> str:
    """Returns the current weather for a city."""
    # Mock weather data
    return f"The weather in {city} is sunny and 25°C."

tools = [get_weather]

# 2. Define custom middleware using the @wrap_tool_call decorator
# This is the modern way to intercept tool calls in LangChain 1.0
@wrap_tool_call
def logging_middleware(request, handler):
    """Middleware that logs tool calls."""
    print(f"\n[Middleware] Intercepting Tool Call: {request.tool_call['name']}")
    print(f"[Middleware] Args: {request.tool_call['args']}")
    
    # Call the handler to execute the tool
    result = handler(request)
    
    # Log the result
    if isinstance(result, ToolMessage):
        print(f"[Middleware] Tool Output: {result.content}")
        
    return result

def run_middleware_agent_example():
    # 3. Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 4. Create the agent with middleware
    print("--- Initializing Modern Agent with Middleware ---")
    # Middleware is passed as a list of functions
    agent = create_agent(llm, tools=tools, middleware=[logging_middleware])

    # 5. Run the agent
    print("\n--- Running Agent with Middleware ---")
    query = "What is the weather in Lisbon?"
    print(f"Query: {query}")
    
    response = agent.invoke({"messages": [("user", query)]})
    
    print(f"\nFinal Answer: {response['messages'][-1].content}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_middleware_agent_example()
