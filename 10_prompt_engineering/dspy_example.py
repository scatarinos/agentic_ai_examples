import os
import dspy
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# 1. Configure DSPy with an LLM
# DSPy uses its own wrappers for LLMs. In recent versions, use dspy.LM.
llm = dspy.LM('openai/gpt-4o-mini', api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=llm)

# 2. Define a Signature
# A signature is a declarative specification of what the module should do.
# It defines inputs and outputs.
class SarcasticQA(dspy.Signature):
    """Answer the question in a sarcastic and witty tone."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="a sarcastic and witty answer")

# 3. Define a Module
# A module is a component that uses signatures. 
# Predict is the simplest module (like a direct prompt).
# ChainOfThought is another built-in module.
class SarcasticBot(dspy.Module):
    def __init__(self):
        super().__init__()
        # We use the built-in ChainOfThought module with our signature
        self.generate_answer = dspy.ChainOfThought(SarcasticQA)

    def forward(self, question):
        return self.generate_answer(question=question)

def run_dspy_example():
    print("\n--- DSPy Introduction Example ---")
    
    bot = SarcasticBot()
    
    # Query 1
    q1 = "How do I make a sandwich?"
    print(f"\nQuestion: {q1}")
    response1 = bot.forward(question=q1)
    print(f"Answer: {response1.answer}")
    
    # Query 2
    q2 = "What is the meaning of life?"
    print(f"\nQuestion: {q2}")
    response2 = bot.forward(question=q2)
    print(f"Answer: {response2.answer}")
    
    print("\n--- Why DSPy? ---")
    print("1. Declarative: You define WHAT you want (Signatures), not HOW to prompt it.")
    print("2. Programmatic: You build modules that can be composed.")
    print("3. Optimizable: DSPy can 'compile' your program by automatically finding the best few-shot examples or instructions.")

if __name__ == "__main__":
    run_dspy_example()
