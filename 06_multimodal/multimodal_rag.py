import os
import base64
from typing import List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

def encode_image(image_path):
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

class MultiModalRAG:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=300)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self.image_map = {} # Maps summary to image path

    def summarize_images(self, image_paths: List[str]):
        """Generate text summaries for a list of images."""
        print("--- Summarizing Images ---")
        summaries = []
        for path in image_paths:
            print(f"Summarizing: {os.path.basename(path)}")
            base64_image = encode_image(path)
            message = HumanMessage(
                content=[
                    {"type": "text", "text": "Describe this image in one detailed sentence for indexing in a search engine."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    },
                ]
            )
            response = self.llm.invoke([message])
            summary = response.content
            summaries.append(summary)
            self.image_map[summary] = path
        return summaries

    def index_summaries(self, summaries: List[str]):
        """Index image summaries in ChromaDB."""
        print("--- Indexing Summaries ---")
        documents = [Document(page_content=s, metadata={"source": self.image_map[s]}) for s in summaries]
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name="multimodal-rag-demo"
        )

    def query(self, user_query: str):
        """Perform Multi-modal RAG: Retrieve summary -> Get image -> Answer with image."""
        print(f"\n--- Querying: '{user_query}' ---")
        
        # 1. Retrieve the most relevant summary
        docs = self.vectorstore.similarity_search(user_query, k=1)
        retrieved_summary = docs[0].page_content
        image_path = docs[0].metadata["source"]
        
        print(f"Retrieved Image: {os.path.basename(image_path)}")
        print(f"Image Summary: {retrieved_summary}")

        # 2. Generate final answer using the retrieved image
        base64_image = encode_image(image_path)
        message = HumanMessage(
            content=[
                {"type": "text", "text": f"Based on this image, please answer: {user_query}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                },
            ]
        )
        response = self.llm.invoke([message])
        
        print("\n--- FINAL ANSWER ---")
        print(response.content)

if __name__ == "__main__":
    # 1. Setup paths
    base_dir = os.path.dirname(__file__)
    images = [
        os.path.join(base_dir, "robot.png"),
        os.path.join(base_dir, "city.png"),
        os.path.join(base_dir, "mountain.png"),
    ]

    # 2. Initialize and Index
    rag = MultiModalRAG()
    summaries = rag.summarize_images(images)
    rag.index_summaries(summaries)

    # 3. Test Queries
    rag.query("What is the robot doing?")
    rag.query("Describe the city atmosphere.")
    rag.query("Is there water in the mountain landscape?")
