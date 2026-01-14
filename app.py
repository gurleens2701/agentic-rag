# ═══════════════════════════════════════════════════════════════════
# 🎨 Interactive UI for Agentic RAG System
# ═══════════════════════════════════════════════════════════════════
"""
Gradio-based user interface with:
- File upload
- Interactive chat
- Agent reasoning display
- Feedback collection
"""

import gradio as gr
from typing import List, Tuple, Dict
from datetime import datetime

# Import our RAG system
from agentic_rag import AgenticRAG, InteractionLog

# ═══════════════════════════════════════════════════════════════════
# 🎨 Global System Instance
# ═══════════════════════════════════════════════════════════════════

print("🚀 Initializing RAG System...")
rag_system = AgenticRAG()
print("✅ RAG System ready!")


# ═══════════════════════════════════════════════════════════════════
# 🔧 UI Handler Functions
# ═══════════════════════════════════════════════════════════════════

def process_pdf_ui(pdf_file) -> str:
    """Process uploaded PDF file."""
    if not pdf_file:
        return "⚠️ No file selected. Please upload a PDF."
    
    result = rag_system.process_pdf(pdf_file.name)
    
    if result['success']:
        return f"""✅ **Document Processed Successfully!**
        
📄 **File:** {result['filename']}
📑 **Pages:** {result['pages']}
📊 **Chunks:** {result['chunks']}

Ready to answer your questions!"""
    else:
        return f"❌ **Processing Failed:** {result.get('error', 'Unknown error')}"


def chat_ui(message: str, history: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], str, str]:
    """Handle chat interaction."""
    if not message.strip():
        return history, "", ""
    
    # Get response from system
    result = rag_system.chat(message)
    
    response = result.get('response', 'No response')
    metadata = result.get('metadata', {})
    
    # Add to history
    history.append((message, response))
    
    # Format reasoning display
    reasoning = format_reasoning(metadata)
    tools_display = format_tools(metadata)
    
    return history, reasoning, tools_display


def format_reasoning(metadata: Dict) -> str:
    """Format agent reasoning for display."""
    if not metadata:
        return "No reasoning steps recorded."
    
    tools_used = metadata.get('tools_used', [])
    agent_reasoning = metadata.get('agent_reasoning', [])
    
    output = f"**🛠️ Tools Used:** {', '.join(tools_used) if tools_used else 'None'}\n\n"
    
    if agent_reasoning:
        output += "**🧠 Reasoning Steps:**\n\n"
        for i, step in enumerate(agent_reasoning, 1):
            tool = step.get('tool', 'Unknown')
            tool_input = step.get('input', '')
            tool_output = step.get('output', '')[:150]
            output += f"**Step {i}: {tool}**\n"
            output += f"- Input: `{tool_input}`\n"
            output += f"- Output: {tool_output}...\n\n"
    
    return output


def format_tools(metadata: Dict) -> str:
    """Format tools information."""
    tools_used = metadata.get('tools_used', [])
    num_steps = metadata.get('num_steps', 0)
    
    return f"Tools: {', '.join(tools_used) if tools_used else 'Direct response'} | Steps: {num_steps}"


def clear_chat():
    """Clear chat history."""
    rag_system.clear_memory()
    return [], "Memory cleared!", ""


# ═══════════════════════════════════════════════════════════════════
# 🎨 Gradio Interface
# ═══════════════════════════════════════════════════════════════════

def create_ui():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="🤖 Agentic RAG System", theme=gr.themes.Soft()) as demo:
        
        gr.Markdown("""
        # 🤖 Agentic RAG System
        
        An intelligent AI that can search documents, browse the web, do calculations, and more!
        
        **How to use:**
        1. Upload a PDF document (optional)
        2. Ask questions in the chat
        3. Watch the agent reason through your query
        """)
        
        with gr.Tab("📄 Upload Document"):
            gr.Markdown("### Upload a PDF to enable document search")
            pdf_input = gr.File(label="Select PDF", file_types=[".pdf"])
            process_btn = gr.Button("🔄 Process Document", variant="primary")
            status_output = gr.Markdown()
            
            process_btn.click(
                fn=process_pdf_ui,
                inputs=[pdf_input],
                outputs=[status_output]
            )
        
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=400,
                        show_copy_button=True
                    )
                    
                    with gr.Row():
                        msg = gr.Textbox(
                            label="Your Question",
                            placeholder="Ask anything...",
                            scale=4
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1)
                    
                    clear_btn = gr.Button("🗑️ Clear Chat")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 🧠 Agent Reasoning")
                    reasoning_output = gr.Markdown(value="Ask a question to see reasoning...")
                    
                    gr.Markdown("### 📊 Tools Used")
                    tools_output = gr.Markdown(value="No tools used yet")
            
            # Event handlers
            send_btn.click(
                fn=chat_ui,
                inputs=[msg, chatbot],
                outputs=[chatbot, reasoning_output, tools_output]
            ).then(lambda: "", outputs=[msg])
            
            msg.submit(
                fn=chat_ui,
                inputs=[msg, chatbot],
                outputs=[chatbot, reasoning_output, tools_output]
            ).then(lambda: "", outputs=[msg])
            
            clear_btn.click(
                fn=clear_chat,
                outputs=[chatbot, reasoning_output, tools_output]
            )
        
        with gr.Tab("ℹ️ Help"):
            gr.Markdown("""
            ### Available Tools
            
            The agent can use these tools:
            
            | Tool | Use Case |
            |------|----------|
            | **DirectAnswer** | General questions, explanations |
            | **DocumentSearch** | Search uploaded PDF |
            | **Calculator** | Math calculations |
            | **TextAnalysis** | Analyze text |
            | **WebSearch** | Current events (requires Tavily API) |
            | **Wikipedia** | Factual information |
            | **LogSearch** | NEW: Search through past conversations |
            
            ### Example Questions
            
            - "What is 125 * 8?" (Calculator)
            - "What does the document say about X?" (Document Search)
            - "What is machine learning?" (Direct Answer)
            - "Latest news about AI" (Web Search)
            """)
        
        gr.Markdown("---\n*Built with LangChain + Gradio*")
    
    return demo


# ═══════════════════════════════════════════════════════════════════
# 🚀 Launch
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🚀 Launching Agentic RAG UI...")
    demo = create_ui()
    demo.launch(
        server_name='0.0.0.0',
        server_port=7860,
        share=False,
        show_error=True
    )