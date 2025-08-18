# AI Document Assistant

A production-ready document Q&A system with intelligent document processing and chat interface.

## 🚀 **Features**

- **HybridChunker**: Uses Docling's intelligent document chunking
- **Multi-source Processing**: Local files, directories, and archives
- **Structured Output**: Pydantic models for consistent LLM responses
- **Progress Tracking**: Real-time progress bars and status updates
- **Intelligent Table Management**: Auto-select appropriate database tables
- **Modern UI**: Streamlit-based interface with comprehensive features

## 📁 **Project Structure**

```
idp-docling/
├── production_chat_app.py      # Main Streamlit application
├── enhanced_batch_processor.py # Core document processing
├── structured_models.py        # Pydantic models for structured output
├── requirements.txt           # Python dependencies
├── data/                      # LanceDB database storage
├── utils/                     # Utility functions
└── venv/                      # Virtual environment
```

## 🛠️ **Setup**

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Ollama**:
   ```bash
   ollama serve
   ollama pull llama2:latest
   ollama pull nomic-embed-text:latest
   ```

3. **Run Application**:
   ```bash
   streamlit run production_chat_app.py --server.port 8502
   ```

## 🎯 **Usage**

1. **Access**: Open http://localhost:8502
2. **Upload Documents**: Go to "📚 Enhanced Batch Processing"
3. **Process**: Documents are chunked using HybridChunker
4. **Chat**: Use "💬 Chat Interface" to query documents

## 🧠 **Technology Stack**

- **Frontend**: Streamlit
- **Backend**: Python, Docling, LanceDB
- **AI Models**: Ollama (llama2, nomic-embed-text)
- **Database**: LanceDB (vector database)
- **Chunking**: Docling HybridChunker

## 📊 **Key Components**

- **Document Processing**: Intelligent text extraction and chunking
- **Vector Search**: Semantic similarity search for context retrieval
- **Structured Output**: Consistent, validated LLM responses
- **Progress Tracking**: Real-time processing status and progress bars
- **Error Handling**: Comprehensive error management and user feedback

---

**Status**: ✅ **Production Ready** - Clean, optimized application with HybridChunker integration
