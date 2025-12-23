import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. Direct Prompting (No CoT)
direct_template = "Answer the following logic puzzle directly: {puzzle}"
direct_prompt = ChatPromptTemplate.from_template(direct_template)
direct_chain = direct_prompt | llm | StrOutputParser()

# 2. Chain-of-Thought Prompting (CoT)
cot_template = """Solve the following logic puzzle. 
First, think step-by-step and explain your reasoning. 
Then, provide the final answer.

Puzzle: {puzzle}

Reasoning:"""
cot_prompt = ChatPromptTemplate.from_template(cot_template)
cot_chain = cot_prompt | llm | StrOutputParser()

def run_cot_example():
    puzzle = "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?"
    
    print("\n--- Chain-of-Thought (CoT) Example ---")
    print(f"\nPuzzle: {puzzle}")
    
    print("\n--- 1. Direct Answer (May fail on complex logic) ---")
    direct_response = direct_chain.invoke({"puzzle": puzzle})
    print(f"Response: {direct_response}")
    
    print("\n--- 2. CoT Answer (Better for reasoning) ---")
    cot_response = cot_chain.invoke({"puzzle": puzzle})
    print(f"Response:\n{cot_response}")

if __name__ == "__main__":
    run_cot_example()
