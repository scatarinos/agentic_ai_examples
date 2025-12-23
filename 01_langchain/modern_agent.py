import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool

# Load environment variables
load_dotenv()

# 1. Define custom tools using the @tool decorator
@tool
def get_word_length(word: str) -> int:
    """Returns the length of a word."""
    return len(word)

@tool
def multiply(a: int, b: int) -> int:
    """Multiplies two integers."""
    return a * b

tools = [get_word_length, multiply]

def run_modern_agent_example():
    # 2. Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 3. Create the agent using the new LangChain 1.0 syntax
    # create_agent is the new standard, built on LangGraph
    print("--- Initializing Modern LangChain 1.0 Agent ---")
    agent = create_agent(llm, tools=tools)

    # 4. Run the agent
    # The new agent abstraction can be invoked directly
    print("\n--- Running Modern Agent ---")
    
    # Example 1: Using the word length tool
    query1 = "How many letters are in the word 'Supercalifragilisticexpialidocious'?"
    print(f"\nQuery: {query1}")
    response1 = agent.invoke({"messages": [("user", query1)]})
    
    # The response contains the full message history
    final_answer1 = response1["messages"][-1].content
    print(f"Final Answer: {final_answer1}")

    # Example 2: Using the multiply tool
    query2 = "What is 987 multiplied by 654?"
    print(f"\nQuery: {query2}")
    response2 = agent.invoke({"messages": [("user", query2)]})
    
    final_answer2 = response2["messages"][-1].content
    print(f"Final Answer: {final_answer2}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_modern_agent_example()
