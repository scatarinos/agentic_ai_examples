import os
import gradio as gr
from typing import TypedDict, Annotated, List, Union
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

# --- 1. Define the State ---
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    research_findings: List[str]
    report: str
    approved: bool

# --- 2. Define the Nodes ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def researcher_node(state: AgentState):
    print("--- Researcher: Finding information ---")
    last_message = state["messages"][-1].content
    
    # Mock research logic (in a real app, this would use a search tool)
    findings = [
        f"Key fact 1 about {last_message}: It is a rapidly evolving field.",
        f"Key fact 2 about {last_message}: Major players include Google, OpenAI, and Meta.",
        f"Key fact 3 about {last_message}: Ethical considerations are becoming paramount."
    ]
    
    return {
        "research_findings": findings,
        "messages": [AIMessage(content=f"I've found some interesting facts about '{last_message}'. Should I proceed to write the report?")]
    }

def writer_node(state: AgentState):
    print("--- Writer: Synthesizing report ---")
    findings_str = "\n".join(state["research_findings"])
    
    prompt = f"""Based on these findings, write a structured report:
    {findings_str}
    
    The report should be in Markdown format and include a title, introduction, and key takeaways."""
    
    response = llm.invoke(prompt)
    return {
        "report": response.content,
        "messages": [AIMessage(content="The report is ready! You can view it in the 'Report' tab.")]
    }

# --- 3. Build the Graph ---
workflow = StateGraph(AgentState)

workflow.add_node("researcher", researcher_node)
workflow.add_node("writer", writer_node)

workflow.set_entry_point("researcher")

# We use an interrupt before the writer to allow for human approval
# In this simple Gradio app, we'll handle the "approval" by checking the user's message
def route_after_research(state: AgentState):
    last_message = state["messages"][-1].content.lower()
    if "yes" in last_message or "proceed" in last_message or "write" in last_message:
        return "writer"
    return END

workflow.add_conditional_edges(
    "researcher",
    route_after_research,
    {
        "writer": "writer",
        END: END
    }
)

workflow.add_edge("writer", END)

# Compile with persistence
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# --- 4. Gradio UI ---
def chat_with_agent(message, history):
    # thread_id for persistence
    config = {"configurable": {"thread_id": "gradio_user"}}
    
    # Prepare input
    inputs = {"messages": [HumanMessage(content=message)]}
    
    # Run the graph
    # Note: In a real app with interrupts, we would use app.get_state() and app.update_state()
    # Here, we're using a simpler conditional edge approach for the demo.
    result = app.invoke(inputs, config)
    
    # Get the last message and the report
    last_msg = result["messages"][-1].content
    report = result.get("report", "No report generated yet.")
    
    return last_msg, report

# Custom Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 AI Research & Content Assistant")
    gr.Markdown("Enter a topic to start the research process. I'll find facts and wait for your approval to write a report.")
    
    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=500)
            msg = gr.Textbox(placeholder="Enter a topic (e.g., 'Quantum Computing')...", label="Your Message")
            clear = gr.Button("Clear History")
            
        with gr.Column(scale=1):
            report_display = gr.Markdown("### 📄 Final Report\n*The report will appear here once generated.*")

    state = gr.State([])

    def user(user_message, history):
        return "", history + [{"role": "user", "content": user_message}]

    def bot(history):
        user_message = history[-1]["content"]
        bot_message, report = chat_with_agent(user_message, history)
        history.append({"role": "assistant", "content": bot_message})
        return history, report

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, [chatbot], [chatbot, report_display]
    )
    clear.click(lambda: ([], "### 📄 Final Report\n*The report will appear here once generated.*"), None, [chatbot, report_display], queue=False)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
