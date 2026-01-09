# 🤖 Agentic RAG System

An intelligent **Retrieval-Augmented Generation** system with autonomous agent capabilities. Built with LangChain, FAISS, and Gradio.

## 🌟 Features

- **🧠 Autonomous Agent** - Uses ReAct (Reasoning + Acting) pattern to decide which tools to use
- **📄 PDF Document Search** - Upload any PDF and ask questions about its contents
- **🔍 Web Search** - Search the internet for current information (via Tavily)
- **📖 Wikipedia** - Access encyclopedic knowledge
- **🧮 Calculator** - Perform mathematical calculations
- **💾 Conversation Memory** - Remembers context across conversations
- **🎯 Multi-tool Reasoning** - Chains multiple tools to answer complex queries

## 🏗️ Architecture

```
User Query → Agent (GPT) → Tool Selection → Execute Tool(s) → Response
                ↓
    ┌──────────────────────────────────┐
    │         Available Tools           │
    ├──────────────────────────────────┤
    │ • DirectAnswer (LLM knowledge)   │
    │ • DocumentSearch (FAISS + PDF)   │
    │ • Calculator (Math operations)   │
    │ • WebSearch (Tavily API)         │
    │ • Wikipedia (Factual lookup)     │
    │ • TextAnalysis (Word stats)      │
    └──────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/YOUR_USERNAME/agentic-rag.git
cd agentic-rag
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file:

```env
OPENAI_API_KEY=your-openai-key-here
TAVILY_API_KEY=your-tavily-key-here  # Optional, for web search
```

### 3. Verify Setup

```bash
python test_setup.py
```

### 4. Launch the UI

```bash
python app.py
```

Visit `http://localhost:7860` in your browser.

## 📁 Project Structure

```
agentic-rag/
├── agentic_rag.py      # Core RAG system with agent logic
├── app.py              # Gradio web interface
├── test_setup.py       # Setup verification script
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed)
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## 🛠️ Core Concepts

### Tool Creation Pattern

```python
Tool(
    name="ToolName",
    func=self.tool_instance.method,
    description="""When to use this tool.
    Input format expected.
    Example usage."""
)
```

### Agent Initialization

```python
agent = initialize_agent(
    tools=tools,
    llm=ChatOpenAI(model="gpt-3.5-turbo"),
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=ConversationBufferMemory(),
    verbose=True
)
```

### RAG Pipeline

```
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAIEmbeddings → FAISS
```

## 🧪 Example Queries

| Query | Tool Used |
|-------|-----------|
| "What is 125 * 8?" | Calculator |
| "What does the document say about pricing?" | DocumentSearch |
| "Explain quantum computing" | DirectAnswer |
| "Latest news about AI in 2025" | WebSearch |
| "Who is Elon Musk?" | Wikipedia |

## 📚 Built With

- [LangChain](https://langchain.com/) - LLM application framework
- [OpenAI](https://openai.com/) - GPT models and embeddings
- [FAISS](https://faiss.ai/) - Vector similarity search
- [Gradio](https://gradio.app/) - Web UI framework
- [Tavily](https://tavily.com/) - Web search API

## 📝 License

MIT License - feel free to use for learning and projects!

## 🙏 Acknowledgments

Built as part of AI Agents Bootcamp coursework.