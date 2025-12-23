import os
import base64
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()

def encode_image(image_path):
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def describe_image(image_path):
    print(f"--- Describing image: {image_path} ---")
    
    # 1. Initialize the vision-capable model
    # GPT-4o-mini is multimodal and very efficient
    llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=300)
    
    # 2. Prepare the image
    base64_image = encode_image(image_path)
    
    # 3. Create the multimodal message
    message = HumanMessage(
        content=[
            {"type": "text", "text": "What is in this image? Describe it in detail but keep it under 100 words."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64_image}"},
            },
        ]
    )
    
    # 4. Invoke the model
    response = llm.invoke([message])
    
    print("\n--- IMAGE DESCRIPTION ---")
    print(response.content)

if __name__ == "__main__":
    image_path = os.path.join(os.path.dirname(__file__), "sample_image.png")
    if os.path.exists(image_path):
        describe_image(image_path)
    else:
        print(f"Error: Image not found at {image_path}")
