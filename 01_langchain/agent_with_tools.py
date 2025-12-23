import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_classic.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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

def run_agent_example():
    # 2. Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 3. Define the prompt template for the agent
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that can use tools to answer questions."),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # 4. Create the agent
    agent = create_openai_functions_agent(llm, tools, prompt)

    # 5. Create the AgentExecutor
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    # 6. Run the agent
    print("--- Running LangChain Agent ---")
    
    # Example 1: Using the word length tool
    query1 = "How many letters are in the word 'Antigravity'?"
    print(f"\nQuery: {query1}")
    response1 = agent_executor.invoke({"input": query1})
    print(f"Final Answer: {response1['output']}")

    # Example 2: Using the multiply tool
    query2 = "What is 123 multiplied by 456?"
    print(f"\nQuery: {query2}")
    response2 = agent_executor.invoke({"input": query2})
    print(f"Final Answer: {response2['output']}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_agent_example()
