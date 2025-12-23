import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables from .env file
load_dotenv()

def run_basic_chain():
    # Initialize the ChatOpenAI model
    # It will automatically look for OPENAI_API_KEY in the environment
    llm = ChatOpenAI(model="gpt-4o-mini")

    # Define messages
    messages = [
        SystemMessage(content="You are a helpful assistant that provides concise answers."),
        HumanMessage(content="What are the main benefits of using LangChain for building AI agents?")
    ]

    # Invoke the model
    print("--- Basic LLM Chain ---")
    response = llm.invoke(messages)
    print(response.content)

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment. Please set it in .env file.")
    else:
        run_basic_chain()
