import os
from dotenv import load_dotenv
from langsmith import Client
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# 1. Enable Tracing
# These environment variables are the standard way to enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Agentic AI Course"
# os.environ["LANGCHAIN_API_KEY"] = "your-api-key" # Should be in .env

def run_langsmith_example():
    print("\n--- LangSmith Integration Example ---")
    
    if not os.getenv("LANGCHAIN_API_KEY"):
        print("WARNING: LANGCHAIN_API_KEY not found. Tracing will not be sent to LangSmith.")
        print("You can get a key at https://smith.langchain.com/")
    
    # 2. Basic Tracing Demonstration
    print("\n1. Running a simple chain with tracing enabled...")
    
    llm = ChatOpenAI(model="gpt-4o-mini")
    prompt = ChatPromptTemplate.from_template("Tell me a short joke about {topic}")
    chain = prompt | llm | StrOutputParser()
    
    # This call will be automatically traced to LangSmith
    response = chain.invoke({"topic": "robots"})
    print(f"Joke: {response}")
    
    # 3. Using the LangSmith Client
    print("\n2. Interacting with the LangSmith Client...")
    client = Client()
    
    try:
        # List recent projects
        projects = list(client.list_projects())
        print(f"Found {len(projects)} projects in your LangSmith account.")
        for p in projects[:3]:
            print(f" - Project: {p.name}")
            
        # 4. Creating a Dataset (Example)
        dataset_name = "Robot Jokes Dataset"
        if not client.has_dataset(dataset_name=dataset_name):
            print(f"\nCreating dataset: {dataset_name}")
            dataset = client.create_dataset(dataset_name=dataset_name)
            client.create_examples(
                inputs=[{"topic": "robots"}, {"topic": "AI"}],
                outputs=[{"answer": "Why did the robot go to the doctor? Because it had a virus!"}, {"answer": "Why was the AI so good at sports? Because it had great algorithms!"}],
                dataset_id=dataset.id
            )
            print("Dataset created successfully.")
        else:
            print(f"\nDataset '{dataset_name}' already exists.")
            
    except Exception as e:
        print(f"Note: Could not interact with LangSmith API (likely missing or invalid API key). Error: {e}")

if __name__ == "__main__":
    run_langsmith_example()
