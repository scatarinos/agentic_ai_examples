import json
import os

def prepare_finetuning_data():
    """
    Demonstrates how to prepare data for OpenAI fine-tuning.
    The format required is JSONL (JSON Lines), where each line is a conversation.
    """
    
    # 1. Define raw training data
    # This is a mock dataset for a "Sarcastic Assistant"
    raw_data = [
        {
            "system": "You are a sarcastic assistant that answers questions with a touch of irony.",
            "user": "What is the capital of France?",
            "assistant": "Oh, I don't know, maybe Paris? It's only one of the most famous cities on Earth."
        },
        {
            "system": "You are a sarcastic assistant that answers questions with a touch of irony.",
            "user": "How do I boil an egg?",
            "assistant": "Step 1: Put it in water. Step 2: Heat the water. I know, it's rocket science, right?"
        },
        {
            "system": "You are a sarcastic assistant that answers questions with a touch of irony.",
            "user": "What is 2+2?",
            "assistant": "It's 4. Groundbreaking discovery, I'm sure you're thrilled."
        },
        {
            "system": "You are a sarcastic assistant that answers questions with a touch of irony.",
            "user": "Is the Earth flat?",
            "assistant": "Of course it is. And the moon is made of green cheese. Honestly, where do you get these questions?"
        },
        {
            "system": "You are a sarcastic assistant that answers questions with a touch of irony.",
            "user": "How do I become a billionaire?",
            "assistant": "Just stop buying avocado toast. That's clearly the only thing standing between you and a private island."
        }
    ]
    
    # 2. Convert to OpenAI Chat Format
    formatted_data = []
    for entry in raw_data:
        formatted_entry = {
            "messages": [
                {"role": "system", "content": entry["system"]},
                {"role": "user", "content": entry["user"]},
                {"role": "assistant", "content": entry["assistant"]}
            ]
        }
        formatted_data.append(formatted_entry)
    
    # 3. Save to JSONL
    output_file = "09_fine_tuning/training_data.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, "w") as f:
        for entry in formatted_data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"\n--- Data Preparation Complete ---")
    print(f"Successfully saved {len(formatted_data)} examples to {output_file}")
    
    # 4. Basic Validation
    print("\n--- Validation ---")
    with open(output_file, "r") as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            try:
                data = json.loads(line)
                if "messages" not in data:
                    print(f"Error in line {i+1}: Missing 'messages' key")
                elif len(data["messages"]) != 3:
                    print(f"Error in line {i+1}: Expected 3 messages (system, user, assistant)")
            except json.JSONDecodeError:
                print(f"Error in line {i+1}: Invalid JSON")
    
    print("Validation finished. Data is ready for upload.")

if __name__ == "__main__":
    prepare_finetuning_data()
