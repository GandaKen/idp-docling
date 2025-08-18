#!/usr/bin/env python3
"""
Production-Ready AI Document Assistant

A comprehensive document Q&A system with:
- Enhanced batch document processing
- Multiple document sources (local, archive, S3, GCS)
- Organized LanceDB tables
- Modern Streamlit UI with proper error handling
- Production-ready architecture

Based on:
- Docling documentation: https://github.com/docling-project/docling
- Streamlit best practices: https://docs.streamlit.io/
"""

import streamlit as st
import requests
import lancedb
from typing import List, Dict, Optional
import json
from datetime import datetime
import time
import tempfile
import os
from pathlib import Path
import pandas as pd

# Import our enhanced batch processor
from enhanced_batch_processor import EnhancedBatchProcessor

# Import structured output models
from structured_models import (
    StructuredResponse, FactualQueryResponse, AnalyticalQueryResponse,
    ComparativeQueryResponse, SummaryQueryResponse, ErrorResponse,
    create_structured_prompt, create_specialized_prompt, 
    validate_llm_response, determine_response_type
)

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_MODEL = "llama2:latest"

# Page configuration
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

def check_ollama_status():
    """Check if Ollama is running and available."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            return CHAT_MODEL in model_names or f"{CHAT_MODEL}:latest" in model_names
        return False
    except:
        return False

def get_database_table():
    """Get the database table, trying both 'docling' and 'documents' names."""
    try:
        db = lancedb.connect("data/lancedb")
        table_names = db.table_names()
        
        # Try to find existing table
        if "docling" in table_names:
            return db.open_table("docling")
        elif "documents_local" in table_names:
            return db.open_table("documents_local")
        elif "documents_archive" in table_names:
            return db.open_table("documents_archive")
        else:
            return None
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return None

def generate_query_embedding(query: str) -> List[float]:
    """Generate embedding for search query using Ollama."""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={
                "model": "nomic-embed-text:latest",
                "prompt": query
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()["embedding"]
        else:
            return [0.0] * 768
    except Exception as e:
        st.error(f"Embedding generation error: {e}")
        return [0.0] * 768

def get_context(query: str, table, num_results: int = 5) -> str:
    """Search vector database for relevant context."""
    try:
        query_embedding = generate_query_embedding(query)
        results = table.search(query_embedding).limit(num_results).to_pandas()
        
        print(f"🔍 Search found {len(results)} results for query: '{query}'")
        
        contexts = []
        for i, (_, row) in enumerate(results.iterrows()):
            text = row['text'].strip()
            if len(text) < 20:
                continue
                
            # Get metadata safely
            metadata = row.get("metadata", {})
            if isinstance(metadata, str):
                # If metadata is a string, try to parse it as JSON
                try:
                    import json
                    metadata = json.loads(metadata)
                except:
                    metadata = {}
            
            filename = metadata.get("filename", "Unknown")
            page_numbers = metadata.get("page_numbers", [])
            
            source_parts = []
            if filename:
                source_parts.append(filename)
            if page_numbers:
                page_str = ', '.join(str(p) for p in page_numbers)
                source_parts.append(f"p. {page_str}")

            source = f"\nSource: {' - '.join(source_parts)}"
            contexts.append(f"{text}{source}")
            
            print(f"   Result {i+1}: {text[:100]}...")

        context_text = "\n\n".join(contexts)
        print(f"✅ Returning {len(contexts)} context sections")
        return context_text
        
    except Exception as e:
        print(f"❌ Context retrieval error: {e}")
        st.error(f"Context retrieval error: {e}")
        return ""

def get_chat_response(messages: List[Dict], context: str) -> StructuredResponse:
    """Generate structured AI response using Ollama."""
    try:
        latest_user_message = None
        for msg in reversed(messages):
            if msg["role"] == "user":
                latest_user_message = msg["content"]
                break
        
        if not latest_user_message:
            return ErrorResponse(
                error_type="no_question",
                error_message="I couldn't find your question. Please try asking again.",
                suggestions=["Make sure your question is clear and specific"]
            )
        
        if not context or context.strip() == "":
            print("❌ No context found for query")
            return ErrorResponse(
                error_type="no_context",
                error_message="I don't have enough information in my knowledge base to answer your question accurately.",
                suggestions=["Try rephrasing your question", "Ask about a different topic", "Upload more documents"]
            )
        
        print(f"📝 Context length: {len(context)} characters")
        print(f"📝 Context preview: {context[:200]}...")
        
        # Determine the appropriate response type based on the query
        response_type = determine_response_type(latest_user_message)
        
        # Create specialized prompt for the response type
        prompt = create_specialized_prompt(latest_user_message, context, response_type)
        
        print(f"🔍 Query type: {response_type.__name__}")
        
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.8,
                    "max_tokens": 1200,  # Increased for structured output
                    "repeat_penalty": 1.1,
                    "top_k": 40
                }
            },
            timeout=120
        )

        if response.status_code == 200:
            response_data = response.json()
            if 'response' in response_data:
                response_text = response_data['response'].strip()
                print(f"🤖 Raw LLM response length: {len(response_text)} characters")
                
                # Validate and parse the structured response
                structured_response = validate_llm_response(response_text, response_type)
                
                if isinstance(structured_response, ErrorResponse):
                    print(f"❌ Structured response validation failed: {structured_response.error_message}")
                    # Fallback to simple structured response
                    return StructuredResponse(
                        query=latest_user_message,
                        answer={
                            "answer": response_text,
                            "answer_type": "factual",
                            "confidence": "medium",
                            "sources": [],
                            "key_points": [],
                            "limitations": "Response validation failed, using raw output",
                            "related_topics": []
                        }
                    )
                
                print(f"✅ Structured response validated successfully")
                return structured_response
            else:
                return ErrorResponse(
                    error_type="unexpected_format",
                    error_message="I received an unexpected response format from the model.",
                    suggestions=["Try asking a different question", "Check if the model is working correctly"]
                )
        else:
            return ErrorResponse(
                error_type="api_error",
                error_message=f"Error calling Ollama API: {response.text}",
                suggestions=["Check if Ollama is running", "Verify the model is available"]
            )
        
    except Exception as e:
        return ErrorResponse(
            error_type="exception",
            error_message=f"Failed to generate response: {str(e)}",
            suggestions=["Check network connection", "Verify Ollama configuration"]
        )

def process_user_input(prompt: str, table):
    """Process user input and generate AI response."""
    if not prompt or len(prompt.strip()) < 3:
        st.warning("⚠️ Please enter a more specific question (at least 3 characters).")
        return
    
    with st.chat_message("user"):
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 1rem;
                border-radius: 15px;
                margin: 0.5rem 0;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
            ">
                {prompt}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.status("🔍 Searching for relevant information...", expanded=False):
        context = get_context(prompt, table)
        
        if context:
            num_sections = len(context.split('\n\n'))
            st.info(f"✅ Found {num_sections} relevant document sections")
        else:
            st.warning("⚠️ No relevant information found in documents")

    with st.chat_message("assistant"):
        with st.spinner("🤖 Generating structured response..."):
            response = get_chat_response(st.session_state.messages, context)
            
            # Handle structured response
            if isinstance(response, ErrorResponse):
                # Display error response
                st.error(f"❌ {response.error_message}")
                if response.suggestions:
                    st.info("💡 Suggestions:")
                    for suggestion in response.suggestions:
                        st.write(f"• {suggestion}")
                
                # Store error message in chat history
                error_content = f"Error: {response.error_message}"
                st.session_state.messages.append({"role": "assistant", "content": error_content})
                
            else:
                # Display structured response
                display_structured_response(response)
                
                # Store structured response in chat history
                response_content = response.answer.answer
                st.session_state.messages.append({"role": "assistant", "content": response_content})

def display_structured_response(response: StructuredResponse):
    """Display structured response with enhanced formatting."""
    
    # Main answer
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            margin: 0.5rem 0;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        ">
            <h4 style="margin: 0 0 1rem 0; color: white;">📝 Answer</h4>
            {response.answer.answer}
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Confidence and type indicators
    col1, col2 = st.columns(2)
    with col1:
        confidence_color = {
            "high": "🟢",
            "medium": "🟡", 
            "low": "🟠",
            "unsure": "🔴"
        }.get(response.answer.confidence, "⚪")
        st.info(f"{confidence_color} Confidence: {response.answer.confidence.title()}")
    
    with col2:
        st.info(f"📊 Type: {response.answer.answer_type.title()}")
    
    # Key points
    if response.answer.key_points:
        st.markdown("### 🔑 Key Points")
        for i, point in enumerate(response.answer.key_points, 1):
            st.markdown(f"**{i}.** {point}")
    
    # Sources
    if response.answer.sources:
        st.markdown("### 📚 Sources")
        for source in response.answer.sources:
            with st.expander(f"📄 {source.filename}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Type:** {source.file_type.value}")
                    if source.page_numbers:
                        st.write(f"**Pages:** {', '.join(map(str, source.page_numbers))}")
                with col2:
                    st.write(f"**Confidence:** {source.confidence.value}")
                    if source.relevance_score:
                        st.write(f"**Relevance:** {source.relevance_score:.2f}")
    
    # Limitations
    if response.answer.limitations:
        st.warning(f"⚠️ **Limitations:** {response.answer.limitations}")
    
    # Related topics
    if response.answer.related_topics:
        st.markdown("### 🔗 Related Topics")
        for topic in response.answer.related_topics:
            st.markdown(f"• {topic}")
    
    # Additional structured data
    if hasattr(response, 'analysis') and response.analysis:
        st.markdown("### 📊 Analysis")
        with st.expander("View Analysis Details", expanded=False):
            st.write(f"**Type:** {response.analysis.analysis_type}")
            if response.analysis.findings:
                st.write("**Findings:**")
                for finding in response.analysis.findings:
                    st.write(f"• {finding}")
            if response.analysis.insights:
                st.write("**Insights:**")
                for insight in response.analysis.insights:
                    st.write(f"• {insight}")
    
    if hasattr(response, 'comparison') and response.comparison:
        st.markdown("### ⚖️ Comparison")
        with st.expander("View Comparison Details", expanded=False):
            st.write(f"**Topic:** {response.comparison.comparison_topic}")
            if response.comparison.similarities:
                st.write("**Similarities:**")
                for similarity in response.comparison.similarities:
                    st.write(f"• {similarity}")
            if response.comparison.differences:
                st.write("**Differences:**")
                for difference in response.comparison.differences:
                    st.write(f"• {difference}")
            st.write(f"**Conclusion:** {response.comparison.conclusion}")
    
    if hasattr(response, 'summary') and response.summary:
        st.markdown("### 📋 Summary")
        with st.expander("View Summary Details", expanded=False):
            st.write(f"**Title:** {response.summary.title}")
            st.write(f"**Summary:** {response.summary.summary}")
            if response.summary.key_topics:
                st.write("**Key Topics:**")
                for topic in response.summary.key_topics:
                    st.write(f"• {topic}")


def display_chat_history():
    """Display chat history with enhanced styling."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        color: white;
                        padding: 1rem;
                        border-radius: 15px;
                        margin: 0.5rem 0;
                        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
                    ">
                        {message["content"]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                        color: white;
                        padding: 1rem;
                        border-radius: 15px;
                        margin: 0.5rem 0;
                        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
                    ">
                        {message["content"]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

def create_enhanced_batch_processing_ui():
    """Create enhanced batch processing interface with the new processor."""
    st.header("📚 Enhanced Batch Document Processing")
    
    # Initialize batch processor
    try:
        processor = EnhancedBatchProcessor()
        st.success("✅ Enhanced batch processor initialized successfully!")
    except Exception as e:
        st.error(f"❌ Failed to initialize batch processor: {e}")
        return
    
    # Check Ollama status
    if not processor.check_ollama_status():
        st.error("❌ Ollama is not running or missing required models.")
        st.info("Please ensure Ollama is running with 'nomic-embed-text:latest' and 'llama2:latest' models.")
        return
    
    # Database stats
    stats = processor.get_database_stats()
    
    # Display current database status
    st.subheader("📊 Current Database Status")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📄 Total Documents", stats["total_documents"])
    with col2:
        st.metric("🔢 Total Chunks", stats["total_chunks"])
    with col3:
        st.metric("💾 Database Size", f"{stats['database_size_mb']:.1f} MB")
    with col4:
        st.metric("📋 Tables", stats["total_tables"])
    
    # Show table breakdown
    if stats["tables"]:
        with st.expander("📋 Table Details", expanded=False):
            for table_name, table_stats in stats["tables"].items():
                st.write(f"**{table_name}**:")
                st.write(f"  - Chunks: {table_stats['total_chunks']}")
                st.write(f"  - Documents: {table_stats['unique_documents']}")
                if table_stats['file_types']:
                    st.write(f"  - File types: {', '.join(table_stats['file_types'].keys())}")
    
    # Document processing section
    st.subheader("📁 Process Documents")
    
    # Source selection
    source_type = st.selectbox(
        "Select Document Source:",
        ["Local Files", "Local Directory", "Archive File (ZIP/TAR)"],
        help="Choose how you want to provide documents for processing"
    )
    
    # Processing configuration
    with st.expander("⚙️ Processing Configuration", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            chunk_size = st.slider("Chunk Size (tokens)", 500, 2000, 1000, 100, 
                                 help="Size of text chunks for processing")
            chunk_overlap = st.slider("Chunk Overlap (tokens)", 0, 500, 200, 50,
                                    help="Overlap between consecutive chunks")
        with col2:
            batch_size = st.selectbox("Embedding Batch Size", [1, 5, 10, 20], index=1,
                                    help="Number of chunks to process embeddings for simultaneously")
            
            # Chunking strategy info
            st.info("🧠 Using Docling's HybridChunker for intelligent document chunking")
            
            # Intelligent table selection
            auto_select_table = st.checkbox("Auto-select appropriate table", value=True,
                                          help="Automatically choose the best table based on file types")
            
            if auto_select_table:
                table_name = st.selectbox("Target Table (Auto-selected)", 
                                        ["Auto-select based on files", "documents_local", "documents_archive", "documents_combined"],
                                        help="Table will be automatically selected based on file analysis")
            else:
                table_name = st.selectbox("Target Table", 
                                        ["documents_local", "documents_archive", "documents_combined"],
                                        help="Manually choose which table to use")
        
        # Data management options
        st.markdown("### 🔄 Data Management")
        col1, col2 = st.columns(2)
        with col1:
            deduplicate = st.checkbox("Skip duplicate files", value=True,
                                    help="Skip files that already exist in the database")
        with col2:
            overwrite = st.checkbox("Overwrite existing files", value=False,
                                  help="Replace existing files with new versions")
        
        if deduplicate and overwrite:
            st.warning("⚠️ Both 'Skip duplicates' and 'Overwrite' are selected. Overwrite will take precedence.")
    
    # Update processor settings
    processor.chunk_size = chunk_size
    processor.chunk_overlap = chunk_overlap
    
    # Process based on source type
    if source_type == "Local Files":
        uploaded_files = st.file_uploader(
            "Choose files to process",
            type=['pdf', 'txt', 'md', 'docx', 'doc', 'csv', 'json', 'xml', 'html'],
            accept_multiple_files=True,
            help="Select multiple files to process"
        )
        
        if uploaded_files:
            # Show table recommendations
            if st.button("🔍 Get Table Recommendations", type="secondary"):
                with st.spinner("Analyzing files and existing tables..."):
                    # Save uploaded files to temporary directory for analysis
                    temp_dir = tempfile.mkdtemp()
                    file_paths = []
                    
                    for uploaded_file in uploaded_files:
                        temp_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_path, 'wb') as f:
                            f.write(uploaded_file.getbuffer())
                        file_paths.append(temp_path)
                    
                    # Get recommendations
                    recommendations = processor.get_table_recommendations(file_paths, "local_file")
                    
                    st.subheader("📊 Table Recommendations")
                    
                    for i, rec in enumerate(recommendations[:5]):  # Show top 5
                        with st.expander(f"📋 {rec['table_name']} (Score: {rec['compatibility_score']:.2f})", expanded=i==0):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Specialization:** {rec['specialization']}")
                                st.write(f"**Existing Documents:** {rec['existing_documents']}")
                                st.write(f"**Existing Chunks:** {rec['existing_chunks']}")
                            with col2:
                                st.write(f"**Recommendation:** {rec['recommendation']}")
                                if rec['compatibility_score'] > 0.8:
                                    st.success("✅ Excellent match")
                                elif rec['compatibility_score'] > 0.6:
                                    st.info("✅ Good match")
                                elif rec['compatibility_score'] > 0.4:
                                    st.warning("⚠️ Acceptable")
                                else:
                                    st.error("❌ Poor match")
                    
                    # Clean up
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
            
            if st.button("🚀 Process Files", type="primary"):
                # Create progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(message, progress):
                    progress_bar.progress(progress)
                    status_text.text(message)
                
                # Save uploaded files to temporary directory
                status_text.text("📁 Preparing files...")
                temp_dir = tempfile.mkdtemp()
                file_paths = []
                
                for uploaded_file in uploaded_files:
                    temp_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(temp_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    file_paths.append(temp_path)
                
                # Process files with enhanced data management and progress tracking
                if auto_select_table and table_name == "Auto-select based on files":
                    table_name = None  # Let the processor auto-select
                
                results = processor.process_local_files(
                    file_paths, 
                    table_name, 
                    deduplicate=deduplicate, 
                    overwrite=overwrite,
                    auto_select_table=auto_select_table,
                    progress_callback=update_progress
                )
                
                # Display results
                st.success(f"✅ Processing completed!")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("✅ Successful", results["successful_files"])
                with col2:
                    st.metric("❌ Failed", results["failed_files"])
                with col3:
                    st.metric("⏭️ Skipped", results["skipped_files"])
                with col4:
                    st.metric("📊 Total Chunks", results["total_chunks"])
                
                if results["overwritten_files"] > 0:
                    st.info(f"🔄 {results['overwritten_files']} files were overwritten")
                
                if results["errors"]:
                    with st.expander("❌ Errors", expanded=False):
                        for error in results["errors"]:
                            st.error(error)
                
                # Clean up
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
    
    elif source_type == "Local Directory":
        directory_path = st.text_input("Enter directory path:", 
                                     help="Path to directory containing documents")
        recursive = st.checkbox("Scan subdirectories recursively", value=True)
        
        if directory_path and st.button("🚀 Process Directory", type="primary"):
            if os.path.exists(directory_path):
                # Create progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(message, progress):
                    progress_bar.progress(progress)
                    status_text.text(message)
                
                status_text.text("📁 Scanning directory...")
                results = processor.process_directory(
                    directory_path, 
                    recursive, 
                    table_name,
                    progress_callback=update_progress
                )
                
                # Display results
                st.success(f"✅ Processing completed!")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("✅ Successful", results["successful_files"])
                with col2:
                    st.metric("❌ Failed", results["failed_files"])
                with col3:
                    st.metric("📊 Total Chunks", results["total_chunks"])
                
                if results["errors"]:
                    with st.expander("❌ Errors", expanded=False):
                        for error in results["errors"]:
                            st.error(error)
            else:
                st.error("❌ Directory path does not exist")
    
    elif source_type == "Archive File (ZIP/TAR)":
        archive_file = st.file_uploader(
            "Choose archive file",
            type=['zip', 'tar', 'tar.gz', 'tgz'],
            help="Upload a ZIP or TAR archive containing documents"
        )
        
        if archive_file and st.button("🚀 Process Archive", type="primary"):
            with st.spinner("Processing archive..."):
                # Save uploaded archive to temporary file
                temp_archive = tempfile.NamedTemporaryFile(delete=False, suffix=Path(archive_file.name).suffix)
                temp_archive.write(archive_file.getbuffer())
                temp_archive.close()
                
                # Process archive
                results = processor.process_archive(temp_archive.name, table_name)
                
                # Display results
                st.success(f"✅ Processing completed!")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("✅ Successful", results["successful_files"])
                with col2:
                    st.metric("❌ Failed", results["failed_files"])
                with col3:
                    st.metric("📊 Total Chunks", results["total_chunks"])
                
                if results["errors"]:
                    with st.expander("❌ Errors", expanded=False):
                        for error in results["errors"]:
                            st.error(error)
                
                # Clean up
                os.unlink(temp_archive.name)

def create_database_management_ui():
    """Create enhanced database management interface."""
    st.header("📊 Database Management")
    
    try:
        processor = EnhancedBatchProcessor()
        stats = processor.get_database_stats()
        
        # Database overview
        st.subheader("📈 Database Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Tables", stats["total_tables"])
        with col2:
            st.metric("Total Documents", stats["total_documents"])
        with col3:
            st.metric("Total Chunks", stats["total_chunks"])
        with col4:
            st.metric("Database Size", f"{stats['database_size_mb']:.1f} MB")
        
        # Table details
        if stats["tables"]:
            st.subheader("📋 Table Details")
            
            for table_name, table_stats in stats["tables"].items():
                with st.expander(f"📊 {table_name}", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Chunks", table_stats["total_chunks"])
                    with col2:
                        st.metric("Documents", table_stats["unique_documents"])
                    with col3:
                        if table_stats["file_types"]:
                            st.write("**File Types:**")
                            for ext, count in table_stats["file_types"].items():
                                st.write(f"  • {ext}: {count}")
                    
                    # Table actions
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button(f"🗑️ Clear {table_name}", key=f"clear_{table_name}"):
                            st.warning(f"⚠️ This will delete all data in {table_name}")
                            if st.button(f"⚠️ Confirm Clear {table_name}", key=f"confirm_clear_{table_name}"):
                                try:
                                    processor.db.drop_table(table_name)
                                    st.success(f"✅ {table_name} cleared successfully!")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"❌ Error clearing table: {e}")
                    
                    with col2:
                        if st.button(f"📥 Export {table_name} Info", key=f"export_{table_name}"):
                            export_data = {
                                'table_name': table_name,
                                'stats': table_stats,
                                'export_date': datetime.now().isoformat()
                            }
                            
                            st.download_button(
                                label=f"📥 Download {table_name} Info",
                                data=json.dumps(export_data, indent=2),
                                file_name=f"{table_name}_info_{int(time.time())}.json",
                                mime="application/json"
                            )
        else:
            st.info("📭 No document tables found in database")
            st.write("Use the Batch Document Processing page to add documents to the database.")
        
        # Global database actions
        st.subheader("🔧 Global Database Actions")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Refresh Database Stats"):
                st.rerun()
        
        with col2:
            if st.button("📊 Export All Database Info"):
                export_data = {
                    'database_stats': stats,
                    'export_date': datetime.now().isoformat()
                }
                
                st.download_button(
                    label="📥 Download All Database Info",
                    data=json.dumps(export_data, indent=2),
                    file_name=f"database_info_{int(time.time())}.json",
                    mime="application/json"
                )
    
    except Exception as e:
        st.error(f"❌ Error accessing database: {e}")

def main():
    """Main application with enhanced UI and navigation."""
    
    # Initialize session state
    if "current_page" not in st.session_state:
        st.session_state.current_page = "💬 Chat Interface"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Enhanced CSS styling
    st.markdown(
        """
        <style>
        /* Main app styling */
        .stApp {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        /* Main container */
        .main .block-container {
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 2rem;
            margin: 1rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(10px);
        }
        
        /* Title styling */
        .main h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            font-weight: 700;
            text-align: center;
            margin-bottom: 2rem;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.1);
        }
        
        /* Chat input styling */
        .stChatInput {
            background: rgba(255, 255, 255, 0.9);
            border-radius: 25px;
            border: 2px solid #667eea;
            padding: 1rem;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        }
        
        /* Custom button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
        }
        
        /* Hide Streamlit default elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        
        /* Custom scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    # Sidebar navigation
    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        page = st.selectbox(
            "Choose a page:",
            ["💬 Chat Interface", "📚 Enhanced Batch Processing", "📊 Database Management"]
        )
        st.session_state.current_page = page
        
        st.markdown("### ⚙️ Settings")
        model_option = st.selectbox("Choose Model", ["llama2:latest", "llama2:7b", "llama2:13b"])
        num_results = st.slider("Number of search results", 1, 10, 5)
        temperature = st.slider("Response creativity", 0.0, 1.0, 0.7, 0.1)
        
        st.markdown("### 🔧 System Status")
        if check_ollama_status():
            st.success("✅ Ollama is running")
        else:
            st.error("❌ Ollama not available")
            st.info("Please start Ollama: `ollama serve`")
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    # Main content based on selected page
    if st.session_state.current_page == "💬 Chat Interface":
        # Enhanced title
        st.markdown(
            """
            <div style="text-align: center; margin-bottom: 2rem;">
                <h1>🤖 AI Document Assistant</h1>
                <p style="font-size: 1.2rem; color: #666; margin-top: -1rem;">
                    Powered by Ollama & Docling • Ask questions about your documents
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Welcome message for new users
        if not st.session_state.messages:
            st.markdown(
                """
                <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 20px; color: white; margin: 2rem 0;">
                    <h2>🎉 Welcome to AI Document Assistant!</h2>
                    <p style="font-size: 1.1rem; margin: 1rem 0;">
                        I can help you find information in your documents. Try asking questions like:
                    </p>
                    <div style="display: flex; justify-content: center; gap: 1rem; flex-wrap: wrap; margin: 1rem 0;">
                        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px;">"What is the main topic?"</span>
                        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px;">"Summarize the key points"</span>
                        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px;">"What are the features?"</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Display chat history
        display_chat_history()
        
        # Chat input (FIXED - no help parameter)
        prompt = st.chat_input("Ask me anything about your documents...")
        
        if prompt:
            table = get_database_table()
            if table:
                process_user_input(prompt, table)
            else:
                st.error("❌ No documents found in database. Please add documents first using the Enhanced Batch Processing page.")
    
    elif st.session_state.current_page == "📚 Enhanced Batch Processing":
        create_enhanced_batch_processing_ui()
    
    elif st.session_state.current_page == "📊 Database Management":
        create_database_management_ui()

if __name__ == "__main__":
    main()
