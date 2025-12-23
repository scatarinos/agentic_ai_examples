import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. Define Examples
examples = [
    {
        "input": "The battery life is amazing, but the screen is a bit dim.",
        "output": "Positive: Battery Life | Negative: Screen Brightness"
    },
    {
        "input": "I love the design, but it's way too expensive for what it offers.",
        "output": "Positive: Design | Negative: Price/Value"
    },
    {
        "input": "The software is buggy, though the customer support was helpful.",
        "output": "Positive: Customer Support | Negative: Software Stability"
    }
]

# 2. Create Few-Shot Prompt Template
example_prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}"),
        ("ai", "{output}"),
    ]
)

few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 3. Combine into a Final Chat Prompt
final_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a product review analyzer. Extract one positive and one negative aspect in the specified format."),
        few_shot_prompt,
        ("human", "{input}"),
    ]
)

chain = final_prompt | llm | StrOutputParser()

def run_few_shot_example():
    print("\n--- Few-Shot Prompting Example ---")
    
    test_input = "The camera takes great photos, but the delivery took forever."
    print(f"\nInput: {test_input}")
    
    response = chain.invoke({"input": test_input})
    print(f"Response: {response}")
    
    test_input_2 = "It's very comfortable to wear, but the material feels cheap."
    print(f"\nInput: {test_input_2}")
    
    response_2 = chain.invoke({"input": test_input_2})
    print(f"Response: {response_2}")

if __name__ == "__main__":
    run_few_shot_example()
