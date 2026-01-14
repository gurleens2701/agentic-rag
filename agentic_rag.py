# ═══════════════════════════════════════════════════════════════════
# 🤖 Agentic RAG System - Main Module
# ═══════════════════════════════════════════════════════════════════
"""
Agentic RAG System with:
- Multi-tool agent (ReAct pattern)
- PDF document search
- Web search (Tavily)
- Wikipedia search
- Calculator
- Conversation memory

Author:  gurleen singh
Version: 1.0
"""

import os
import json
import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import pickle

# Load environment variables FIRST (before any API calls)
from dotenv import load_dotenv
load_dotenv()

# Verify API key is loaded
if not os.getenv('OPENAI_API_KEY'):
    raise ValueError("❌ OPENAI_API_KEY not found! Add it to your .env file")

# LangChain imports
from langchain.agents import initialize_agent, AgentType
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.memory import ConversationBufferMemory

# Tool imports
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# Tavily Search
try:
    from langchain_community.tools.tavily_search import TavilySearchResults
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print("⚠️  Tavily not available. Install: pip install tavily-python")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agentic_rag.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# 📊 Data Classes
# ═══════════════════════════════════════════════════════════════════

@dataclass
class InteractionLog:
    """Log entry for each user interaction."""
    timestamp: str
    query: str
    response: str
    agent_steps: List[Dict]
    tools_used: List[str]
    feedback: Optional[str] = None
    feedback_timestamp: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════
# 🧠 Memory Manager
# ═══════════════════════════════════════════════════════════════════

class MemoryManager:
    """Manages conversation memory and interaction history."""
    
    def __init__(self, memory_path: str = "memory_store"):
        """Initialize memory management system."""
        self.memory_path = Path(memory_path)
        self.memory_path.mkdir(exist_ok=True)
        self.interaction_history: List[InteractionLog] = []
        self._load_memory()
        logger.info("🧠 Memory Manager initialized")
    
    def add_interaction(self, query: str, response: str, 
                        agent_steps: List[Dict], tools_used: List[str]):
        """Add a new interaction to memory."""
        interaction = InteractionLog(
            timestamp=datetime.now().isoformat(),
            query=query,
            response=response,
            agent_steps=agent_steps,
            tools_used=tools_used
        )
        self.interaction_history.append(interaction)
        self._save_memory()
        logger.info(f"💾 Interaction saved (total: {len(self.interaction_history)})")
    
    def add_feedback(self, interaction_index: int, feedback: str):
        """Add user feedback to a specific interaction."""
        if 0 <= interaction_index < len(self.interaction_history):
            self.interaction_history[interaction_index].feedback = feedback
            self.interaction_history[interaction_index].feedback_timestamp = datetime.now().isoformat()
            self._save_memory()
            logger.info(f"👍/👎 Feedback added to interaction {interaction_index}")
    
    def clear_memory(self):
        """Clear all interaction history."""
        self.interaction_history = []
        self._save_memory()
        logger.info("🗑️ All conversation history cleared")
    
    def _save_memory(self):
        """Save interaction history to disk."""
        history_file = self.memory_path / "interaction_history.pkl"
        with open(history_file, 'wb') as f:
            pickle.dump(self.interaction_history, f)
    
    def _load_memory(self):
        """Load interaction history from disk."""
        history_file = self.memory_path / "interaction_history.pkl"
        if history_file.exists():
            try:
                with open(history_file, 'rb') as f:
                    self.interaction_history = pickle.load(f)
                logger.info(f"📂 Loaded {len(self.interaction_history)} past interactions")
            except Exception as e:
                logger.warning(f"⚠️ Could not load memory: {e}")


# ═══════════════════════════════════════════════════════════════════
# 🛠️ Custom Tools
# ═══════════════════════════════════════════════════════════════════

class DocumentSearchTool:
    """Custom tool for searching uploaded documents."""
    
    def __init__(self, vectorstore: Optional[FAISS] = None):
        self.vectorstore = vectorstore
    
    def search(self, query: str) -> str:
        """Search the uploaded document for relevant information."""
        if not self.vectorstore:
            return "No document has been uploaded yet. Please upload a PDF first."
        
        try:
            docs = self.vectorstore.similarity_search(query, k=4)
            
            if not docs:
                return "No relevant information found in the document."
            
            results = []
            for i, doc in enumerate(docs, 1):
                page = doc.metadata.get('page', 'N/A')
                content = doc.page_content[:300]
                results.append(f"[Source {i} - Page {page}]\n{content}...")
            
            return "\n\n".join(results)
        
        except Exception as e:
            logger.error(f"Error in document search: {e}")
            return f"Error searching document: {str(e)}"
    
    def update_vectorstore(self, vectorstore: FAISS):
        """Update the vectorstore when a new document is uploaded."""
        self.vectorstore = vectorstore

    


class PythonCalculatorTool:
    """Custom tool for mathematical calculations."""
    
    def calculate(self, expression: str) -> str:
        """Safely evaluate mathematical expressions."""
        try:
            import math
            
            safe_dict = {
                'abs': abs, 'round': round, 'min': min, 'max': max,
                'sum': sum, 'pow': pow,
                'sqrt': math.sqrt, 'sin': math.sin, 'cos': math.cos,
                'tan': math.tan, 'log': math.log, 'exp': math.exp,
                'pi': math.pi, 'e': math.e
            }
            
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return f"Result: {result}"
        
        except Exception as e:
            return f"Error calculating '{expression}': {str(e)}"


class TextAnalysisTool:
    """Custom tool for text analysis tasks."""
    
    def analyze(self, text: str) -> str:
        """Analyze text: counts words, extracts keywords, provides summary."""
        try:
            if not text or len(text.strip()) < 3:
                return "Text too short to analyze."
            
            words = text.split()
            word_count = len(words)
            char_count = len(text)
            
            from collections import Counter
            meaningful_words = [w.lower() for w in words if len(w) > 4 and w.isalnum()]
            if meaningful_words:
                common = Counter(meaningful_words).most_common(5)
                keywords = [word for word, count in common]
                keywords_str = ', '.join(keywords)
            else:
                keywords_str = "None found"
            
            result = f"""TEXT ANALYSIS:
• Words: {word_count}
• Characters: {char_count}
• Top Keywords: {keywords_str}"""
            
            return result
        
        except Exception as e:
            return f"Error analyzing text: {str(e)}"


class SessionMemoryTool:
    """Tool to search the interaction_history.pkl file."""
    def __init__(self, memory_manager: MemoryManager):
        self.mm = memory_manager

    def get_first_question(self, query: str) -> str:
        """Retrieves the very first interaction from the logs."""
        history = self.mm.interaction_history
        if not history:
            return "This is our very first conversation!"
        
        first = history[0]
        return f"The first thing you ever asked was: '{first.query}' on {first.timestamp}"

# ═══════════════════════════════════════════════════════════════════
# 🤖 Agentic RAG System
# ═══════════════════════════════════════════════════════════════════

class AgenticRAG:
    """
    Agentic RAG System using initialize_agent method.
    Uses: AgentType.CONVERSATIONAL_REACT_DESCRIPTION
    """
    
    def __init__(self, memory_path: str = "memory_store"):
        """Initialize the Agentic RAG System."""
        logger.info("🚀 Initializing Agentic RAG System...")
        
        # Core components
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore: Optional[FAISS] = None
        self.document_metadata: Dict[str, Any] = {}
        self.difficulty_level = "beginner"
        
        
        
        # Memory manager
        self.memory_manager = MemoryManager(memory_path)
        
        # Custom tool instances
        self.doc_search_tool = DocumentSearchTool()
        self.calculator_tool = PythonCalculatorTool()
        self.text_analysis_tool = TextAnalysisTool()
        self.session_tool = SessionMemoryTool(self.memory_manager)
        
        # Conversation memory for agent
        self.agent_memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output"
        )
        
        # Agent executor
        self.agent_executor = None
        self._initialize_agent()
        self._load_recent_conversations_to_memory()
        
        logger.info("✅ Agentic RAG System initialized")
    
    def _load_recent_conversations_to_memory(self):
        """Load recent conversations into agent memory."""
        recent = self.memory_manager.interaction_history[-10:]
        
        for interaction in recent:
            self.agent_memory.save_context(
                {"input": interaction.query},
                {"output": interaction.response}
            )
        
        if recent:
            logger.info(f"📚 Loaded {len(recent)} past conversations into agent memory")
    
    def _initialize_agent(self):
        """Initialize agent with tools."""
        logger.info("🔧 Initializing agent...")
        
        tools = self._create_tools()

        # Create a dynamic prefix based on state
        prefix = (
        f"You are a helpful tutor. CURRENT MODE: {self.difficulty_level.upper()}. "
        f"If mode is BEGINNER, use simple language and analogies. "
        f"If mode is EXPERT, use technical terms and deep logic. "
        "Respond using the ReAct format (Thought/Action/Action Input/Observation)."
    )   
        
        def handle_parsing_error(error) -> str:
            return (
                "ERROR: Invalid format. Use this format:\n"
                "Thought: [reasoning]\n"
                "Action: [tool name]\n"
                "Action Input: [input]\n"
            )
        

        
        try:
            self.agent_executor = initialize_agent(
                tools=tools,
                llm=self.llm,
                agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
                verbose=True,
                memory=self.agent_memory,
                handle_parsing_errors=handle_parsing_error,
                max_iterations=6,
                early_stopping_method="generate",
                agent_kwargs={"prefix": prefix},
                return_intermediate_steps=True
            )
            logger.info(f"✅ Agent initialized with {len(tools)} tools")
        except Exception as e:
            logger.error(f"❌ Failed to initialize agent: {e}")
            raise
    
    def _create_tools(self) -> List[Tool]:
        """Create all available tools for the agent."""
        
        tools = []
        
        # 1. Direct Answer Tool
        tools.append(Tool(
            name="DirectAnswer",
            func=lambda query: self.llm.invoke(query).content,
            description="""Answer questions directly using LLM knowledge.
Use for: facts, concepts, explanations, general knowledge.
ALWAYS use this UNLESS user needs: document search, calculations, or web search."""
        ))
        
        # 2. Document Search Tool
        tools.append(Tool(
            name="DocumentSearch",
            func=self.doc_search_tool.search,
            description="""Search the uploaded PDF document.
Use when: user mentions "document", "PDF", "file", or asks about uploaded content.
Input: Search keywords."""
        ))
        
        # 3. Calculator Tool
        tools.append(Tool(
            name="Calculator",
            func=self.calculator_tool.calculate,
            description="""Perform mathematical calculations.
Use when: User asks to calculate or do math.
Input: Math expression (e.g., "25*4", "sqrt(16)")."""
        ))
        
        # 4. Text Analysis Tool
        tools.append(Tool(
            name="TextAnalysis",
            func=self.text_analysis_tool.analyze,
            description="""Analyze text for word count, keywords, summary.
Use when: User asks to ANALYZE text.
Input: The text to analyze."""
        ))

        # Add it to the tools list
        tools.append(Tool(
        name="LogSearch",
        func=self.session_tool.get_first_question,
        description="Use this ONLY when the user asks about past conversations, previous sessions, or 'the first thing' they ever said."
    ))
        
        # 5. Web Search Tool (Tavily)
        if TAVILY_AVAILABLE and os.getenv('TAVILY_API_KEY'):
            try:
                tavily_tool = TavilySearchResults(
                    max_results=3,
                    name="WebSearch",
                    description="""Search the internet for current information.
Use when: User asks for "latest", "current", "today", "2024", "2025".
Input: Search query."""
                )
                tools.append(tavily_tool)
                logger.info("✅ Tavily WebSearch tool added")
            except Exception as e:
                logger.warning(f"⚠️ Tavily failed: {e}")
        
        # 6. Wikipedia Tool
        wikipedia_tool = WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(),
            name="Wikipedia",
            description="""Search Wikipedia for factual information.
Use when: User needs biographical or historical facts.
Input: Search topic."""
        )
        tools.append(wikipedia_tool)
        
        logger.info(f"📦 Created {len(tools)} tools: {[t.name for t in tools]}")

        # 7. The Difficulty Tool
        def change_mode(level: str) -> str:
            # Update the state variable
            self.difficulty_level = "expert" if "expert" in level.lower() else "beginner"
            
            # IMPORTANT: Re-run the initialization to update the prefix!
            # self._initialize_agent() 
            
            return f"System updated: Now operating in {self.difficulty_level} mode."

        tools.append(Tool(
            name="SetDifficulty",
            func=change_mode,
            description="Use this when the user says 'I am an expert', 'Talk to me like a pro', or 'Explain simply'."
        ))
        return tools
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Process PDF document and create vector database."""
        try:
            logger.info(f"📄 Processing PDF: {pdf_path}")
            
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            
            if not pages:
                return {'success': False, 'error': 'No content extracted from PDF'}
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separators=["\n\n", "\n", " ", ""]
            )
            chunks = text_splitter.split_documents(pages)
            
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
            self.doc_search_tool.update_vectorstore(self.vectorstore)
            self.vectorstore.save_local("faiss_index")
            
            self.document_metadata = {
                'filename': Path(pdf_path).name,
                'pages': len(pages),
                'chunks': len(chunks),
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"✅ PDF processed: {len(pages)} pages, {len(chunks)} chunks")
            
            return {
                'success': True,
                'filename': self.document_metadata['filename'],
                'pages': len(pages),
                'chunks': len(chunks)
            }
            
        except Exception as e:
            logger.error(f"❌ PDF processing failed: {e}")
            return {'success': False, 'error': str(e)}
    
    def chat(self, query: str) -> Dict[str, Any]:
        """Main chat interface."""
        if not self.agent_executor:
            return {
                "response": "❌ Agent not initialized.",
                "metadata": {"error": "Agent initialization failed"}
            }
        
        try:
            logger.info(f"💬 Processing: {query[:100]}...")
            
            result = self.agent_executor.invoke({"input": query})
            
            response = result.get('output', 'No response generated')
            intermediate_steps = result.get('intermediate_steps', [])
            
            tools_used = []
            agent_steps = []
            
            for step in intermediate_steps:
                if len(step) >= 2:
                    action, observation = step[0], step[1]
                    tool_name = action.tool if hasattr(action, 'tool') else 'Unknown'
                    tool_input = action.tool_input if hasattr(action, 'tool_input') else ''
                    
                    if tool_name not in tools_used:
                        tools_used.append(tool_name)
                    
                    agent_steps.append({
                        'tool': tool_name,
                        'input': str(tool_input)[:100],
                        'output': str(observation)[:200]
                    })
            
            self.memory_manager.add_interaction(
                query=query,
                response=response,
                agent_steps=agent_steps,
                tools_used=tools_used
            )
            
            return {
                "response": response,
                "metadata": {
                    "tools_used": tools_used,
                    "num_steps": len(agent_steps),
                    "agent_reasoning": agent_steps
                },
                "conversation_id": len(self.memory_manager.interaction_history) - 1
            }
            
        except Exception as e:
            logger.error(f"❌ Error in chat: {e}")
            import traceback
            traceback.print_exc()
            return {
                "response": f"❌ Error: {str(e)}",
                "metadata": {"error": str(e)}
            }
        
    
    
    def add_feedback(self, conversation_id: int, feedback: str):
        """Add user feedback to a conversation."""
        self.memory_manager.add_feedback(conversation_id, feedback)
    
    def get_conversation_history(self, num_interactions: int = 10) -> List[InteractionLog]:
        """Get recent conversation history."""
        return self.memory_manager.interaction_history[-num_interactions:]
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.memory_manager.clear_memory()
        self.agent_memory.clear()
        logger.info("🗑️ Memory cleared")
    
    def export_logs(self, filepath: str = "interaction_logs.json") -> bool:
        """Export interaction logs to JSON."""
        try:
            logs = [asdict(log) for log in self.memory_manager.interaction_history]
            with open(filepath, 'w') as f:
                json.dump(logs, f, indent=2)
            logger.info(f"📤 Logs exported to {filepath}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to export logs: {e}")
            return False


# ═══════════════════════════════════════════════════════════════════
# 🧪 Testing
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🧪 Testing Agentic RAG System...")
    print("=" * 60)
    
    try:
        system = AgenticRAG()
        
        # Test queries
        test_queries = [
            "What is 25 * 4 + 10?",
            "What is machine learning?",
        ]
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"Q: {query}")
            result = system.chat(query)
            print(f"A: {result['response']}")
            print(f"Tools used: {result['metadata']['tools_used']}")
        
        print("\n" + "=" * 60)
        print("✅ Test completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()