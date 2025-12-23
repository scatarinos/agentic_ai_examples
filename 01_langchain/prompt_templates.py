import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

def run_prompt_template_example():
    # Initialize model
    llm = ChatOpenAI(model="gpt-4o-mini")

    # Define a prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a creative writer. Write a short {genre} story about {topic}."),
        ("user", "Write the story.")
    ])

    # Define an output parser
    output_parser = StrOutputParser()

    # Create a chain using the pipe operator (|)
    chain = prompt_template | llm | output_parser

    # Invoke the chain
    print("--- Prompt Template and Output Parser Example ---")
    response = chain.invoke({"genre": "science fiction", "topic": "a robot learning to paint"})
    print(response)

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
    else:
        run_prompt_template_example()
