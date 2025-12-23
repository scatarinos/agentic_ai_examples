# 🤖 Agentic AI Examples

This repository is a comprehensive collection of examples and patterns for building state-of-the-art **Agentic AI** systems. It covers everything from basic LangChain calls to complex multi-agent architectures, advanced RAG techniques, and end-to-end applications.

## 🚀 Key Topics Covered

- **LangChain & LangGraph**: Basic chains, role-based agents, supervisor patterns, and complex state machines.
- **Advanced RAG**: Self-RAG, Corrective RAG (CRAG), Hybrid Search (Vector + Keyword), and GraphRAG.
- **Multi-Agent Frameworks**: Hands-on examples with **CrewAI** and **AutoGen (0.4+)**.
- **Evaluation & Tracing**: RAGAS for metric-based evaluation and LangSmith for deep tracing and debugging.
- **Deployment**: FastAPI integration and Dockerization for production-ready agents.
- **Fine-tuning**: Data preparation (JSONL) and OpenAI fine-tuning job management.
- **Advanced Prompting**: Chain-of-Thought (CoT), Few-Shot prompting, and **DSPy** for programmatic optimization.

## 📂 Project Structure

- `01_langchain/`: Basic LLM chains, prompt templates, and agents.
- `02_rag_basics/`: Simple RAG, Self-RAG, CRAG, Hybrid Search, and GraphRAG.
- `03_vector_databases/`: ChromaDB and FAISS implementations.
- `04_llamaindex/`: Data loading and indexing examples.
- `05_langgraph/`: State graphs, persistence, HITL, subgraphs, and visualization.
- `06_multimodal/`: Vision-based RAG and image description.
- `07_deployment/`: FastAPI server and Docker configuration.
- `08_evaluation/`: RAGAS evaluation and LangSmith integration.
- `09_fine_tuning/`: Data preparation and job management scripts.
- `10_prompt_engineering/`: CoT, Few-Shot, and DSPy examples.
- `11_end_to_end_app/`: **AI Research Assistant** with a Gradio UI.
- `12_crewai/`: Sequential multi-agent workflows.
- `13_autogen/`: Conversational multi-agent teams.

## 🛠️ Setup & Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/<your-username>/agentic_ai_examples.git
   cd agentic_ai_examples
   ```

2. **Create and activate a virtual environment**:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy the example environment file and add your API keys:
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

## 🏃 Running Examples

You can run any example script directly from the root directory:

```bash
# Run the basic LangChain example
python 01_langchain/basic_chain.py

# Run the end-to-end Gradio app
python 11_end_to_end_app/app.py
```

_Built with ❤️ during the Agentic AI Course._
