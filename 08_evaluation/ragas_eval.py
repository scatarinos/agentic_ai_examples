import os
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables
load_dotenv()

# 1. Prepare the evaluation dataset
# In a real scenario, you would collect these from your RAG pipeline's logs
data_sample = {
    "question": [
        "What is the capital of France?",
        "Who wrote '1984'?",
        "What is the distance between the Earth and the Moon?"
    ],
    "answer": [
        "The capital of France is Paris.",
        "George Orwell wrote the novel '1984'.",
        "The average distance is about 384,400 kilometers."
    ],
    "contexts": [
        ["Paris is the capital and most populous city of France."],
        ["'1984' is a dystopian social science fiction novel by English novelist George Orwell."],
        ["The Moon is Earth's only natural satellite. It is at an average distance of 384,400 km from Earth."]
    ],
    "ground_truth": [
        "Paris",
        "George Orwell",
        "384,400 km"
    ]
}

dataset = Dataset.from_dict(data_sample)

# 2. Initialize LLM and Embeddings for RAGAS
# RAGAS uses an LLM to grade the responses
llm = ChatOpenAI(model="gpt-4o-mini")
embeddings = OpenAIEmbeddings()

def run_evaluation():
    print("\n--- Running RAGAS Evaluation ---")
    
    # 3. Run the evaluation
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=llm,
        embeddings=embeddings
    )
    
    # 4. Print results
    print("\n--- EVALUATION RESULTS ---")
    print(result)
    
    # Convert to pandas for a nicer table if available
    try:
        df = result.to_pandas()
        print("\nDetailed Scores per Question:")
        print(df[["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])
    except Exception:
        pass

if __name__ == "__main__":
    run_evaluation()
