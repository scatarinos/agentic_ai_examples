# Agentic AI Knowledge Consolidation Roadmap

This document tracks the learning path and examples for consolidating knowledge on key Agentic AI topics.

## Project Structure

- `01_langchain/`: Basic and advanced LangChain examples.
- `02_rag_basics/`: RAG concepts using LangChain and ChromaDB.
- `03_vector_databases/`: Specific examples for ChromaDB and FAISS.
- `04_llamaindex/`: LlamaIndex specific examples.
- `05_langgraph/`: State-based agentic workflows.
- `requirements.txt`: Project dependencies.
- `.env`: Environment variables (API keys).

## Completed Examples

### LangChain

- `01_langchain/basic_chain.py`: Simple LLM call.
- `01_langchain/prompt_templates.py`: Using PromptTemplates and OutputParsers.
- `01_langchain/agent_with_tools.py`: LangChain Agent with custom tools.
- `01_langchain/modern_agent.py`: Modern LangChain 1.0 Agent using `create_agent`.
- `01_langchain/agent_with_middleware.py`: Modern Agent with custom logging middleware.

### Advanced RAG

- `02_rag_basics/self_rag.py`: Self-RAG implementation using LangGraph.
- `02_rag_basics/corrective_rag.py`: Corrective RAG (CRAG) implementation.

### Vector Databases & RAG

- `03_vector_databases/chroma_example.py`: Basic ChromaDB operations.
- `03_vector_databases/faiss_example.py`: Basic FAISS operations.
- `02_rag_basics/simple_rag.py`: A complete RAG pipeline.

### LlamaIndex

- `04_llamaindex/basic_query.py`: Loading data and querying.

### LangGraph

- `05_langgraph/simple_graph.py`: A basic state machine.
- `05_langgraph/multi_agent_supervisor.py`: Multi-agent collaboration using a Supervisor pattern.
- `05_langgraph/visualize_graph.py`: Example of how to visualize LangGraph graphs.
- `05_langgraph/persistence_example.py`: Saving state across sessions using MemorySaver.
- `05_langgraph/human_in_the_loop.py`: Interrupting the graph for user approval.
- `05_langgraph/custom_reducers.py`: Complex state management with custom reducers.
- `05_langgraph/time_travel.py`: Viewing, replaying, and forking state history.
- `05_langgraph/subgraphs.py`: Modular architectures using subgraphs.

### Deployment

- `07_deployment/app.py`: FastAPI integration for LangGraph agents.
- `07_deployment/Dockerfile`: Containerizing the agent application.
- `07_deployment/docker-compose.yml`: Orchestrating the deployment.

### Evaluation

- `08_evaluation/ragas_eval.py`: RAG evaluation using RAGAS metrics.
- `08_evaluation/langsmith_example.py`: Tracing and evaluation with LangSmith.

### Advanced RAG

- `02_rag_basics/hybrid_search.py`: Combining vector and keyword search.
- `02_rag_basics/graph_rag.py`: Implementing GraphRAG concepts.

### Fine-tuning

- `09_fine_tuning/prepare_data.py`: Preparing datasets for fine-tuning.
- `09_fine_tuning/manage_job.py`: Starting and monitoring fine-tuning jobs.

### Advanced Prompt Engineering

- `10_prompt_engineering/chain_of_thought.py`: Explicit reasoning steps.
- `10_prompt_engineering/few_shot.py`: Providing examples for better performance.
- `10_prompt_engineering/dspy_example.py`: Programmatic prompt optimization with DSPy.

### End-to-End Application

- `11_end_to_end_app/app.py`: AI Research & Content Assistant with Gradio UI.

### Multi-Agent Frameworks

- `12_crewai/crew_example.py`: Sequential agent workflow with CrewAI.
- `13_autogen/autogen_example.py`: Conversational agent interaction with AutoGen.

### Multimodal

- `06_multimodal/basic_vision.py`: Basic image description using GPT-4o-mini.
- `06_multimodal/multimodal_rag.py`: Multi-modal RAG example using image summarization.

## Future Expansions (Planned)

- [ ] **CrewAI/AutoGen**: Integration examples.
