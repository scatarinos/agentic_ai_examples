import os
from multi_agent_supervisor import app

def visualize_graph():
    print("--- Visualizing LangGraph ---")
    
    try:
        # 1. Generate Mermaid PNG (requires pygraphviz or mermaid.ink API access)
        # This returns a PNG byte string
        png_data = app.get_graph().draw_mermaid_png()
        
        output_path = "graph.png"
        with open(output_path, "wb") as f:
            f.write(png_data)
        print(f"Graph saved as {output_path}")
        
    except Exception as e:
        print(f"Could not generate PNG: {e}")
    
    # 2. Generate Mermaid string (no dependencies)
    mermaid_string = app.get_graph().draw_mermaid()
    
    # 3. Save as Markdown file for preview
    md_output_path = "graph.md"
    with open(md_output_path, "w") as f:
        f.write("```mermaid\n")
        f.write(mermaid_string)
        f.write("\n```")
    print(f"Graph saved as {md_output_path} (for Mermaid preview)")
    
    print("\nMermaid Diagram String:")
    print("-" * 20)
    print(mermaid_string)
    print("-" * 20)
    print("\nYou can paste this string into https://mermaid.live to view the graph.")

if __name__ == "__main__":
    visualize_graph()
