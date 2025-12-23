import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI()

def manage_finetuning():
    """
    Demonstrates how to manage fine-tuning jobs using the OpenAI API.
    Note: This script requires a valid OPENAI_API_KEY and will incur costs if a job is actually started.
    """
    
    print("\n--- OpenAI Fine-tuning Management ---")
    
    training_file_path = "09_fine_tuning/training_data.jsonl"
    
    if not os.path.exists(training_file_path):
        print(f"Error: Training file {training_file_path} not found. Run prepare_data.py first.")
        return

    # 1. Upload the training file
    print(f"\n1. Uploading training file: {training_file_path}...")
    try:
        # In a real scenario, you would uncomment this:
        # response = client.files.create(
        #     file=open(training_file_path, "rb"),
        #     purpose="fine-tune"
        # )
        # file_id = response.id
        # print(f"File uploaded successfully. File ID: {file_id}")
        
        print("[MOCK] File uploaded successfully. File ID: file-mock123")
        file_id = "file-mock123"
        
    except Exception as e:
        print(f"Error uploading file: {e}")
        return

    # 2. Create a fine-tuning job
    print(f"\n2. Creating fine-tuning job for model 'gpt-4o-mini-2024-07-18'...")
    try:
        # In a real scenario, you would uncomment this:
        # job = client.fine_tuning.jobs.create(
        #     training_file=file_id,
        #     model="gpt-4o-mini-2024-07-18"
        # )
        # job_id = job.id
        # print(f"Fine-tuning job created. Job ID: {job_id}")
        
        print("[MOCK] Fine-tuning job created. Job ID: ftjob-mock456")
        job_id = "ftjob-mock456"
        
    except Exception as e:
        print(f"Error creating job: {e}")
        return

    # 3. List and check status of jobs
    print("\n3. Listing recent fine-tuning jobs...")
    try:
        # In a real scenario, you would use:
        # jobs = client.fine_tuning.jobs.list(limit=5)
        # for job in jobs:
        #     print(f"ID: {job.id}, Model: {job.model}, Status: {job.status}")
        
        print(f"[MOCK] ID: {job_id}, Model: gpt-4o-mini-2024-07-18, Status: validating_files")
        
    except Exception as e:
        print(f"Error listing jobs: {e}")

    print("\n--- Summary: When to Fine-tune vs. RAG ---")
    print("1. Use RAG when: You need to provide the model with new, factual information (e.g., your company's latest docs).")
    print("2. Use Fine-tuning when: You want to teach the model a specific tone, style, or output format (e.g., sarcastic assistant, JSON-only output).")
    print("3. Pro Tip: Often, the best results come from combining both!")

if __name__ == "__main__":
    manage_finetuning()
