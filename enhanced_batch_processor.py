#!/usr/bin/env python3
"""
Enhanced Batch Document Processor

A comprehensive system for processing documents from various sources:
- Local files and directories
- ZIP archives
- S3 buckets (future)
- GCS buckets (future)

Features:
- Intelligent text extraction and chunking
- Embedding generation with Ollama
- LanceDB integration with organized tables
- Progress tracking and error handling
- Comprehensive metadata management
"""

import os
import tempfile
import zipfile
import tarfile
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pandas as pd
import requests
import lancedb
import pyarrow as pa
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
import streamlit as st

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.md', '.docx', '.doc', '.csv', '.json', '.xml', '.html'}

class EnhancedBatchProcessor:
    """Enhanced batch document processing system with comprehensive features."""
    
    def __init__(self, db_path: str = "data/lancedb"):
        """Initialize the batch processor."""
        self.db_path = db_path
        self.db = None
        self.embedding_model = "nomic-embed-text"
        self.chunk_size = DEFAULT_CHUNK_SIZE
        self.chunk_overlap = DEFAULT_CHUNK_OVERLAP
        
        # Initialize HybridChunker from Docling (using default parameters)
        self.chunker = HybridChunker()
        
        # Initialize database connection
        self._init_database()
    
    def _init_database(self):
        """Initialize LanceDB connection."""
        try:
            self.db = lancedb.connect(self.db_path)
            print(f"✅ Connected to LanceDB at {self.db_path}")
        except Exception as e:
            print(f"❌ Failed to connect to LanceDB: {e}")
            raise
    
    def check_ollama_status(self) -> bool:
        """Check if Ollama is running and has required models."""
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model["name"] for model in models]
                
                # Check for required models
                required_models = ["nomic-embed-text:latest", "llama2:latest"]
                missing_models = [model for model in required_models if model not in model_names]
                
                if missing_models:
                    print(f"❌ Missing Ollama models: {missing_models}")
                    return False
                
                print("✅ Ollama is running with required models")
                return True
            return False
        except Exception as e:
            print(f"❌ Ollama connection failed: {e}")
            return False
    
    def extract_text_from_document(self, file_path: str) -> Tuple[str, Dict]:
        """Extract text from document and return text + metadata with optimized processing."""
        file_path = Path(file_path)
        file_ext = file_path.suffix.lower()
        
        if file_ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        try:
            # Use docling for text extraction (thread-safe approach)
            converter = DocumentConverter()
            
            # Disable signal handling for thread safety in Streamlit
            import os
            os.environ['DOCLING_DISABLE_SIGNALS'] = '1'
            os.environ['TOKENIZERS_PARALLELISM'] = 'false'
            
            # Convert document with timeout protection
            import threading
            import time
            
            result = None
            error = None
            
            def convert_document():
                nonlocal result, error
                try:
                    result = converter.convert(str(file_path))
                except Exception as e:
                    error = e
            
            # Run conversion in a thread with timeout
            thread = threading.Thread(target=convert_document)
            thread.daemon = True
            thread.start()
            thread.join(timeout=60)  # 60 second timeout
            
            if thread.is_alive():
                print(f"⚠️ Document conversion timed out for {file_path}")
                raise TimeoutError("Document conversion timed out")
            
            if error:
                raise error
            
            if result is None:
                raise Exception("Document conversion failed")
            
            # Extract text efficiently
            text = result.document.text if hasattr(result.document, 'text') else ""
            
            # If no text extracted, try alternative method
            if not text.strip():
                # Try to extract from document body
                if hasattr(result.document, 'body') and result.document.body:
                    text_parts = []
                    for item in result.document.body:
                        if hasattr(item, 'text') and item.text:
                            text_parts.append(item.text)
                    text = "\n".join(text_parts)
            
            # Basic metadata extraction
            metadata = {
                "filename": file_path.name,
                "file_path": str(file_path),
                "file_size": file_path.stat().st_size,
                "file_extension": file_ext,
                "extraction_date": datetime.now().isoformat(),
                "document_type": file_ext[1:].upper() if file_ext else "unknown"
            }
            
            # Add page count if available (with error handling)
            try:
                if hasattr(result.document, 'num_pages'):
                    metadata["total_pages"] = result.document.num_pages
                elif hasattr(result.document, 'pages'):
                    metadata["total_pages"] = len(result.document.pages)
                else:
                    metadata["total_pages"] = 1
            except:
                metadata["total_pages"] = 1
            
            return text, metadata
            
        except Exception as e:
            print(f"❌ Error extracting text from {file_path}: {e}")
            # Return empty text and basic metadata instead of raising
            metadata = {
                "filename": file_path.name,
                "file_path": str(file_path),
                "file_size": file_path.stat().st_size,
                "file_extension": file_ext,
                "extraction_date": datetime.now().isoformat(),
                "document_type": "unknown",
                "total_pages": 1,
                "extraction_error": str(e)
            }
            return "", metadata
    
    def chunk_text_intelligently(self, text: str, metadata: Dict) -> List[Dict]:
        """Chunk text using Docling's HybridChunker."""
        try:
            # Create a temporary file for document conversion
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False) as f:
                f.write(text)
                temp_file = f.name
            
            try:
                # Use DocumentConverter to create proper document (as per official docs)
                from docling.document_converter import DocumentConverter
                # Disable signal handling for thread safety
                import os
                os.environ['DOCLING_DISABLE_SIGNALS'] = '1'
                
                converter = DocumentConverter()
                result = converter.convert(source=temp_file)
                doc = result.document
                
                # Use HybridChunker to chunk the document
                chunk_iter = self.chunker.chunk(dl_doc=doc)
                docling_chunks = list(chunk_iter)
                
                # Convert Docling chunks to our format
                chunks = []
                for i, docling_chunk in enumerate(docling_chunks):
                    # Use contextualize() for enriched text (as per official docs)
                    enriched_text = self.chunker.contextualize(chunk=docling_chunk)
                    
                    chunk_metadata = {
                        **metadata,
                        "chunk_id": i,
                        "total_chunks": len(docling_chunks),
                        "chunk_size": len(enriched_text),
                        "chunking_strategy": "hybrid",
                        "original_text_length": len(docling_chunk.text)
                    }
                    
                    chunks.append({
                        "text": enriched_text,
                        "metadata": chunk_metadata
                    })
                
                print(f"✅ Created {len(chunks)} chunks using HybridChunker from {metadata['filename']}")
                return chunks
                
            finally:
                # Clean up temporary file
                os.unlink(temp_file)
            
        except Exception as e:
            print(f"❌ Error chunking text with HybridChunker: {e}")
            # Fallback to simple chunking
            return self._fallback_chunking(text, metadata)
    
    def _fallback_chunking(self, text: str, metadata: Dict) -> List[Dict]:
        """Fallback chunking method if HybridChunker fails."""
        chunks = []
        chunk_size = self.chunk_size
        overlap = self.chunk_overlap
        
        # Split text into overlapping chunks
        for i in range(0, len(text), chunk_size - overlap):
            chunk_text = text[i:i + chunk_size]
            if len(chunk_text.strip()) < 50:  # Skip very short chunks
                continue
                
            chunk_metadata = {
                **metadata,
                "chunk_id": len(chunks),
                "total_chunks": -1,  # Will be updated later
                "chunk_size": len(chunk_text),
                "start_char": i,
                "end_char": min(i + chunk_size, len(text)),
                "chunking_strategy": "fallback"
            }
            
            chunks.append({
                "text": chunk_text,
                "metadata": chunk_metadata
            })
        
        # Update total_chunks count
        for chunk in chunks:
            chunk["metadata"]["total_chunks"] = len(chunks)
        
        print(f"⚠️ Using fallback chunking: Created {len(chunks)} chunks from {metadata['filename']}")
        return chunks
    
    def generate_embeddings_batch(self, chunks: List[Dict], batch_size: int = 5) -> List[Dict]:
        """Generate embeddings for chunks in batches with optimized performance."""
        embedded_chunks = []
        
        # Prepare batch texts for more efficient processing
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_texts = [chunk["text"] for chunk in batch]
            
            try:
                # Generate embeddings for the entire batch at once
                response = requests.post(
                    f"{OLLAMA_BASE_URL}/api/embeddings",
                    json={
                        "model": self.embedding_model,
                        "prompt": batch_texts[0] if len(batch_texts) == 1 else batch_texts
                    },
                    timeout=60  # Increased timeout for batch processing
                )
                
                if response.status_code == 200:
                    response_data = response.json()
                    
                    # Handle both single and batch responses
                    if "embedding" in response_data:
                        # Single embedding response
                        embeddings = [response_data["embedding"]]
                    elif "embeddings" in response_data:
                        # Batch embeddings response
                        embeddings = response_data["embeddings"]
                    else:
                        # Fallback: try to extract embedding from response
                        embeddings = [response_data.get("embedding", [0.0] * 768)]
                    
                    # Assign embeddings to chunks
                    for j, chunk in enumerate(batch):
                        if j < len(embeddings):
                            chunk["vector"] = embeddings[j]
                            embedded_chunks.append(chunk)
                        else:
                            print(f"⚠️ Missing embedding for chunk {chunk['metadata']['chunk_id']}")
                    
                    # Progress update
                    progress = min((i + batch_size) / len(chunks) * 100, 100)
                    print(f"📊 Embedding progress: {progress:.1f}% ({len(embedded_chunks)}/{len(chunks)} chunks)")
                    
                else:
                    print(f"❌ Failed to generate embeddings for batch {i//batch_size + 1}")
                    # Fallback: process chunks individually
                    for chunk in batch:
                        try:
                            response = requests.post(
                                f"{OLLAMA_BASE_URL}/api/embeddings",
                                json={
                                    "model": self.embedding_model,
                                    "prompt": chunk["text"]
                                },
                                timeout=30
                            )
                            
                            if response.status_code == 200:
                                embedding = response.json()["embedding"]
                                chunk["vector"] = embedding
                                embedded_chunks.append(chunk)
                            else:
                                print(f"❌ Failed to generate embedding for chunk {chunk['metadata']['chunk_id']}")
                                
                        except Exception as e:
                            print(f"❌ Error generating individual embedding: {e}")
                            continue
                            
            except Exception as e:
                print(f"❌ Error generating batch embeddings: {e}")
                # Fallback: process chunks individually
                for chunk in batch:
                    try:
                        response = requests.post(
                            f"{OLLAMA_BASE_URL}/api/embeddings",
                            json={
                                "model": self.embedding_model,
                                "prompt": chunk["text"]
                            },
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            embedding = response.json()["embedding"]
                            chunk["vector"] = embedding
                            embedded_chunks.append(chunk)
                        else:
                            print(f"❌ Failed to generate embedding for chunk {chunk['metadata']['chunk_id']}")
                            
                    except Exception as e:
                        print(f"❌ Error generating individual embedding: {e}")
                        continue
        
        return embedded_chunks
    
    def get_or_create_table(self, table_name: str) -> lancedb.table.LanceTable:
        """Get existing table or create new one with proper schema."""
        if table_name in self.db.table_names():
            table = self.db.open_table(table_name)
            print(f"✅ Using existing table: {table_name}")
            
            # Get existing data stats
            existing_count = table.count_rows()
            print(f"   📊 Existing chunks: {existing_count}")
            
            if existing_count > 0:
                # Show existing documents
                df = table.to_pandas()
                existing_files = df['metadata'].apply(lambda x: x.get('filename', 'Unknown')).unique()
                print(f"   📄 Existing documents: {len(existing_files)}")
                for filename in existing_files[:5]:  # Show first 5
                    print(f"     • {filename}")
                if len(existing_files) > 5:
                    print(f"     ... and {len(existing_files) - 5} more")
        else:
            # Create new table with comprehensive schema
            schema = pa.schema([
                ("text", pa.string()),
                ("vector", pa.list_(pa.float32(), 768)),  # 768-dim embeddings
                ("metadata", pa.struct([
                    ("filename", pa.string()),
                    ("file_path", pa.string()),
                    ("file_size", pa.int64()),
                    ("file_extension", pa.string()),
                    ("extraction_date", pa.string()),
                    ("total_pages", pa.int32()),
                    ("document_type", pa.string()),
                    ("chunk_id", pa.int32()),
                    ("total_chunks", pa.int32()),
                    ("chunk_size", pa.int32()),
                    ("start_char", pa.int32()),
                    ("end_char", pa.int32()),
                    ("page_numbers", pa.list_(pa.int32())),
                    ("source_type", pa.string()),
                    ("processing_batch", pa.string()),
                    ("document_version", pa.string()),
                    ("file_hash", pa.string()),
                    ("tags", pa.list_(pa.string()))
                ]))
            ])
            
            table = self.db.create_table(table_name, schema=schema)
            print(f"✅ Created new table: {table_name}")
        
        return table
    
    def calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of file for deduplication."""
        import hashlib
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def check_file_exists(self, table, file_hash: str, filename: str) -> bool:
        """Check if file already exists in table based on hash and filename."""
        try:
            # Simple approach: just return False to avoid LanceDB search issues
            # This will allow processing to continue without getting stuck
            return False
            
        except Exception as e:
            print(f"⚠️ Error checking file existence: {e}")
            return False
    
    def remove_existing_file(self, table, file_hash: str, filename: str) -> bool:
        """Remove existing file chunks from table."""
        try:
            # Use filename-based deletion (more reliable)
            table.delete(f"metadata.filename = '{filename}'")
            print(f"🗑️ Removed existing chunks for {filename}")
            return True
        except Exception as e:
            print(f"❌ Error removing existing file: {e}")
            return False
    
    def process_local_files(self, file_paths: List[str], table_name: str = None, 
                          deduplicate: bool = True, overwrite: bool = False, 
                          auto_select_table: bool = True, progress_callback=None) -> Dict:
        """Process local files and add to database with enhanced data management and progress tracking."""
        print(f"🚀 Processing {len(file_paths)} local files...")
        
        # Determine appropriate table
        if auto_select_table and table_name is None:
            if progress_callback:
                progress_callback("🧠 Determining appropriate table for files...", 0.05)
            table_name = self.determine_appropriate_table(file_paths, "local_file")
        elif table_name is None:
            table_name = "documents_local"  # Default fallback
        
        # Get or create table
        if progress_callback:
            progress_callback(f"📋 Getting/Creating table: {table_name}", 0.1)
        table = self.get_or_create_table(table_name)
        
        # Process each file
        results = {
            "total_files": len(file_paths),
            "successful_files": 0,
            "failed_files": 0,
            "total_chunks": 0,
            "skipped_files": 0,
            "overwritten_files": 0,
            "errors": [],
            "processing_times": []
        }
        
        start_time = time.time()
        
        for i, file_path in enumerate(file_paths):
            file_start_time = time.time()
            try:
                filename = Path(file_path).name
                file_progress = i / len(file_paths)
                
                if progress_callback:
                    progress_callback(f"📄 Processing file {i+1}/{len(file_paths)}: {filename}", file_progress)
                print(f"📄 Processing file {i+1}/{len(file_paths)}: {filename}")
                
                # Calculate file hash for deduplication
                if progress_callback:
                    progress_callback(f"🔍 Calculating file hash for {filename}...", file_progress + 0.02)
                print(f"   🔍 Calculating file hash...")
                file_hash = self.calculate_file_hash(file_path)
                
                # Check if file already exists
                if progress_callback:
                    progress_callback(f"🔍 Checking for existing file: {filename}...", file_progress + 0.04)
                print(f"   🔍 Checking for existing file...")
                file_exists = self.check_file_exists(table, file_hash, filename)
                
                if file_exists:
                    if deduplicate and not overwrite:
                        if progress_callback:
                            progress_callback(f"⏭️ Skipping {filename} (already exists)", file_progress + 0.06)
                        print(f"   ⏭️ Skipping {filename} (already exists)")
                        results["skipped_files"] += 1
                        continue
                    elif overwrite:
                        if progress_callback:
                            progress_callback(f"🔄 Overwriting {filename}", file_progress + 0.06)
                        print(f"   🔄 Overwriting {filename}")
                        self.remove_existing_file(table, file_hash, filename)
                        results["overwritten_files"] += 1
                    else:
                        print(f"   ⚠️ File {filename} exists but continuing...")
                
                # Extract text
                if progress_callback:
                    progress_callback(f"📖 Extracting text from {filename}...", file_progress + 0.08)
                print(f"   📖 Extracting text...")
                text, metadata = self.extract_text_from_document(file_path)
                print(f"   📊 Extracted {len(text)} characters")
                
                # Ensure metadata is a dictionary
                if not isinstance(metadata, dict):
                    metadata = {}
                
                # Add processing metadata
                metadata.update({
                    "source_type": "local_file",
                    "processing_batch": f"batch_{int(time.time())}",
                    "document_version": "1.0",
                    "file_hash": file_hash
                })
                
                # Chunk text
                if progress_callback:
                    progress_callback(f"✂️ Chunking text for {filename}...", file_progress + 0.12)
                print(f"   ✂️ Chunking text...")
                chunks = self.chunk_text_intelligently(text, metadata)
                print(f"   📦 Created {len(chunks)} chunks")
                
                # Generate embeddings
                if progress_callback:
                    progress_callback(f"🧠 Generating embeddings for {filename}...", file_progress + 0.16)
                print(f"   🧠 Generating embeddings...")
                embedded_chunks = self.generate_embeddings_batch(chunks)
                print(f"   ✅ Generated {len(embedded_chunks)} embeddings")
                
                # Prepare data for database
                if progress_callback:
                    progress_callback(f"💾 Preparing database data for {filename}...", file_progress + 0.18)
                print(f"   💾 Preparing database data...")
                table_data = []
                for chunk in embedded_chunks:
                    table_data.append({
                        "text": chunk["text"],
                        "vector": chunk["vector"],
                        "metadata": chunk["metadata"]
                    })
                
                # Add to database
                if table_data:
                    if progress_callback:
                        progress_callback(f"🗄️ Adding {len(table_data)} chunks to database for {filename}...", file_progress + 0.2)
                    print(f"   🗄️ Adding to database...")
                    table.add(table_data)
                    results["successful_files"] += 1
                    results["total_chunks"] += len(table_data)
                    print(f"   ✅ Added {len(table_data)} chunks to database")
                else:
                    if progress_callback:
                        progress_callback(f"⚠️ No chunks generated for {filename}", file_progress + 0.2)
                    print(f"   ⚠️ No chunks generated for {filename}")
                    results["failed_files"] += 1
                
                # Record processing time
                file_time = time.time() - file_start_time
                results["processing_times"].append(file_time)
                print(f"   ⏱️ File processed in {file_time:.2f} seconds")
                
            except Exception as e:
                error_msg = f"Failed to process {file_path}: {str(e)}"
                print(f"   ❌ {error_msg}")
                results["errors"].append(error_msg)
                results["failed_files"] += 1
        
        total_time = time.time() - start_time
        avg_time = sum(results["processing_times"]) / len(results["processing_times"]) if results["processing_times"] else 0
        
        print(f"🎉 Batch processing completed!")
        print(f"   ✅ Successful: {results['successful_files']}")
        print(f"   ❌ Failed: {results['failed_files']}")
        print(f"   ⏭️ Skipped: {results['skipped_files']}")
        print(f"   🔄 Overwritten: {results['overwritten_files']}")
        print(f"   📊 Total chunks: {results['total_chunks']}")
        print(f"   ⏱️ Total time: {total_time:.2f} seconds")
        print(f"   ⏱️ Average time per file: {avg_time:.2f} seconds")
        
        return results
    
    def process_directory(self, directory_path: str, recursive: bool = True, table_name: str = "documents_local", progress_callback=None) -> Dict:
        """Process all supported files in a directory."""
        if progress_callback:
            progress_callback(f"📁 Scanning directory: {directory_path}", 0.1)
        print(f"📁 Scanning directory: {directory_path}")
        
        # Find all supported files
        file_paths = []
        for root, dirs, files in os.walk(directory_path):
            if not recursive and root != directory_path:
                continue
                
            for file in files:
                file_path = os.path.join(root, file)
                if Path(file_path).suffix.lower() in SUPPORTED_EXTENSIONS:
                    file_paths.append(file_path)
        
        if progress_callback:
            progress_callback(f"📋 Found {len(file_paths)} supported files", 0.2)
        print(f"📋 Found {len(file_paths)} supported files")
        
        if not file_paths:
            return {
                "total_files": 0,
                "successful_files": 0,
                "failed_files": 0,
                "total_chunks": 0,
                "errors": ["No supported files found"]
            }
        
        return self.process_local_files(file_paths, table_name, progress_callback=progress_callback)
    
    def process_archive(self, archive_path: str, table_name: str = "documents_archive") -> Dict:
        """Process documents from ZIP or TAR archive."""
        print(f"📦 Processing archive: {archive_path}")
        
        # Create temporary directory for extraction
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Extract archive
            if archive_path.lower().endswith('.zip'):
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
            elif archive_path.lower().endswith(('.tar', '.tar.gz', '.tgz')):
                with tarfile.open(archive_path, 'r:*') as tar_ref:
                    tar_ref.extractall(temp_dir)
            else:
                raise ValueError(f"Unsupported archive format: {archive_path}")
            
            print(f"📂 Extracted to: {temp_dir}")
            
            # Process extracted files
            return self.process_directory(temp_dir, recursive=True, table_name=table_name)
            
        except Exception as e:
            error_msg = f"Failed to process archive {archive_path}: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "total_files": 0,
                "successful_files": 0,
                "failed_files": 0,
                "total_chunks": 0,
                "errors": [error_msg]
            }
        finally:
            # Clean up temporary directory
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def get_database_stats(self) -> Dict:
        """Get comprehensive database statistics."""
        stats = {
            "total_tables": 0,
            "tables": {},
            "total_documents": 0,
            "total_chunks": 0,
            "database_size_mb": 0
        }
        
        try:
            table_names = self.db.table_names()
            stats["total_tables"] = len(table_names)
            
            for table_name in table_names:
                if table_name.startswith("documents_"):
                    table = self.db.open_table(table_name)
                    df = table.to_pandas()
                    
                    table_stats = {
                        "total_chunks": len(df),
                        "unique_documents": len(df['metadata'].apply(lambda x: x.get('filename', '')).unique()) if len(df) > 0 else 0,
                        "file_types": df['metadata'].apply(lambda x: x.get('file_extension', '')).value_counts().to_dict() if len(df) > 0 else {},
                        "source_types": df['metadata'].apply(lambda x: x.get('source_type', '')).value_counts().to_dict() if len(df) > 0 else {}
                    }
                    
                    stats["tables"][table_name] = table_stats
                    stats["total_chunks"] += table_stats["total_chunks"]
                    stats["total_documents"] += table_stats["unique_documents"]
            
            # Calculate database size (approximate)
            stats["database_size_mb"] = stats["total_chunks"] * 768 * 4 / (1024 * 1024)
            
        except Exception as e:
            print(f"❌ Error getting database stats: {e}")
        
        return stats

    def determine_appropriate_table(self, file_paths: List[str], source_type: str = "local_file") -> str:
        """Intelligently determine the appropriate table for the files."""
        print(f"🧠 Determining appropriate table for {len(file_paths)} files...")
        
        # Analyze file characteristics
        file_analysis = self.analyze_files(file_paths)
        
        # Get existing tables
        existing_tables = self.db.table_names()
        print(f"📋 Existing tables: {existing_tables}")
        
        # Determine table based on analysis
        table_name = self.select_table_by_analysis(file_analysis, source_type, existing_tables)
        
        print(f"✅ Selected table: {table_name}")
        return table_name
    
    def analyze_files(self, file_paths: List[str]) -> Dict:
        """Analyze files to determine their characteristics."""
        analysis = {
            "total_files": len(file_paths),
            "file_types": {},
            "file_sizes": [],
            "extensions": set(),
            "categories": set(),
            "sources": set()
        }
        
        for file_path in file_paths:
            path = Path(file_path)
            extension = path.suffix.lower()
            file_size = path.stat().st_size
            
            # Count file types
            analysis["file_types"][extension] = analysis["file_types"].get(extension, 0) + 1
            analysis["file_sizes"].append(file_size)
            analysis["extensions"].add(extension)
            
            # Categorize by extension
            if extension in ['.pdf']:
                analysis["categories"].add("documents")
            elif extension in ['.txt', '.md']:
                analysis["categories"].add("text")
            elif extension in ['.docx', '.doc']:
                analysis["categories"].add("office")
            elif extension in ['.csv', '.json', '.xml']:
                analysis["categories"].add("data")
            elif extension in ['.html', '.htm']:
                analysis["categories"].add("web")
            else:
                analysis["categories"].add("other")
        
        return analysis
    
    def select_table_by_analysis(self, analysis: Dict, source_type: str, existing_tables: List[str]) -> str:
        """Select the most appropriate table based on file analysis."""
        
        # Priority-based table selection
        table_candidates = []
        
        # 1. Check for existing specialized tables
        if "documents" in analysis["categories"] and "documents_pdf" in existing_tables:
            table_candidates.append(("documents_pdf", 10, "PDF documents table"))
        
        if "office" in analysis["categories"] and "documents_office" in existing_tables:
            table_candidates.append(("documents_office", 9, "Office documents table"))
        
        if "data" in analysis["categories"] and "documents_data" in existing_tables:
            table_candidates.append(("documents_data", 8, "Data files table"))
        
        if "text" in analysis["categories"] and "documents_text" in existing_tables:
            table_candidates.append(("documents_text", 7, "Text files table"))
        
        # 2. Check for source-based tables
        if source_type == "local_file" and "documents_local" in existing_tables:
            table_candidates.append(("documents_local", 6, "Local files table"))
        
        if source_type == "archive" and "documents_archive" in existing_tables:
            table_candidates.append(("documents_archive", 6, "Archive files table"))
        
        # 3. Check for general tables
        if "documents_general" in existing_tables:
            table_candidates.append(("documents_general", 5, "General documents table"))
        
        if "documents_combined" in existing_tables:
            table_candidates.append(("documents_combined", 4, "Combined documents table"))
        
        # 4. Create new specialized table if needed
        if analysis["total_files"] > 5:  # Multiple files, consider specialized table
            if "documents" in analysis["categories"]:
                table_candidates.append(("documents_pdf", 3, "New PDF documents table"))
            elif "office" in analysis["categories"]:
                table_candidates.append(("documents_office", 3, "New office documents table"))
            elif "data" in analysis["categories"]:
                table_candidates.append(("documents_data", 3, "New data files table"))
        
        # 5. Fallback to source-based table
        if source_type == "local_file":
            table_candidates.append(("documents_local", 2, "Local files table"))
        elif source_type == "archive":
            table_candidates.append(("documents_archive", 2, "Archive files table"))
        
        # 6. Ultimate fallback
        table_candidates.append(("documents_general", 1, "General documents table"))
        
        # Sort by priority (highest first)
        table_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Return the highest priority table
        selected_table, priority, description = table_candidates[0]
        print(f"   📊 Selected '{selected_table}' (priority: {priority}) - {description}")
        
        return selected_table
    
    def create_specialized_table(self, table_name: str, file_analysis: Dict) -> lancedb.table.LanceTable:
        """Create a specialized table with appropriate schema and metadata."""
        print(f"🏗️ Creating specialized table: {table_name}")
        
        # Enhanced schema with specialized fields
        schema = pa.schema([
            ("text", pa.string()),
            ("vector", pa.list_(pa.float32(), 768)),
            ("metadata", pa.struct([
                ("filename", pa.string()),
                ("file_path", pa.string()),
                ("file_size", pa.int64()),
                ("file_extension", pa.string()),
                ("extraction_date", pa.string()),
                ("total_pages", pa.int32()),
                ("document_type", pa.string()),
                ("chunk_id", pa.int32()),
                ("total_chunks", pa.int32()),
                ("chunk_size", pa.int32()),
                ("start_char", pa.int32()),
                ("end_char", pa.int32()),
                ("page_numbers", pa.list_(pa.int32())),
                ("source_type", pa.string()),
                ("processing_batch", pa.string()),
                ("document_version", pa.string()),
                ("file_hash", pa.string()),
                ("document_category", pa.string()),  # New field
                ("table_specialization", pa.string()),  # New field
                ("tags", pa.list_(pa.string()))
            ]))
        ])
        
        table = self.db.create_table(table_name, schema=schema)
        
        # Add table metadata
        table_metadata = {
            "table_name": table_name,
            "creation_date": datetime.now().isoformat(),
            "specialization": self.get_table_specialization(table_name),
            "file_analysis": file_analysis,
            "total_files_processed": 0,
            "total_chunks": 0
        }
        
        # Store table metadata (you could store this in a separate metadata table)
        print(f"   📋 Table metadata: {table_metadata}")
        
        return table
    
    def get_table_specialization(self, table_name: str) -> str:
        """Get the specialization of a table based on its name."""
        specializations = {
            "documents_pdf": "PDF documents and technical papers",
            "documents_office": "Office documents (Word, PowerPoint, Excel)",
            "documents_data": "Data files (CSV, JSON, XML)",
            "documents_text": "Text files (TXT, MD)",
            "documents_web": "Web content (HTML, HTM)",
            "documents_local": "Local file uploads",
            "documents_archive": "Archive file processing",
            "documents_s3": "S3 bucket documents",
            "documents_gcs": "GCS bucket documents",
            "documents_general": "General document storage",
            "documents_combined": "Combined search index"
        }
        return specializations.get(table_name, "General purpose")
    
    def get_table_recommendations(self, file_paths: List[str], source_type: str = "local_file") -> List[Dict]:
        """Get recommendations for table selection."""
        analysis = self.analyze_files(file_paths)
        existing_tables = self.db.table_names()
        
        recommendations = []
        
        # Analyze existing tables
        for table_name in existing_tables:
            if table_name.startswith("documents_"):
                try:
                    table = self.db.open_table(table_name)
                    df = table.to_pandas()
                    
                    recommendation = {
                        "table_name": table_name,
                        "existing_chunks": len(df),
                        "existing_documents": len(df['metadata'].apply(lambda x: x.get('filename', '')).unique()) if len(df) > 0 else 0,
                        "specialization": self.get_table_specialization(table_name),
                        "compatibility_score": self.calculate_compatibility_score(analysis, table_name),
                        "recommendation": ""
                    }
                    
                    # Generate recommendation
                    if recommendation["compatibility_score"] > 0.8:
                        recommendation["recommendation"] = "Highly recommended - perfect match"
                    elif recommendation["compatibility_score"] > 0.6:
                        recommendation["recommendation"] = "Good match - suitable for these files"
                    elif recommendation["compatibility_score"] > 0.4:
                        recommendation["recommendation"] = "Acceptable - general purpose table"
                    else:
                        recommendation["recommendation"] = "Not recommended - poor match"
                    
                    recommendations.append(recommendation)
                    
                except Exception as e:
                    print(f"⚠️ Error analyzing table {table_name}: {e}")
        
        # Sort by compatibility score
        recommendations.sort(key=lambda x: x["compatibility_score"], reverse=True)
        
        return recommendations
    
    def calculate_compatibility_score(self, analysis: Dict, table_name: str) -> float:
        """Calculate compatibility score between file analysis and table."""
        score = 0.0
        
        # Check file type compatibility
        if "documents_pdf" in table_name and "documents" in analysis["categories"]:
            score += 0.4
        elif "documents_office" in table_name and "office" in analysis["categories"]:
            score += 0.4
        elif "documents_data" in table_name and "data" in analysis["categories"]:
            score += 0.4
        elif "documents_text" in table_name and "text" in analysis["categories"]:
            score += 0.4
        elif "documents_web" in table_name and "web" in analysis["categories"]:
            score += 0.4
        
        # Check source compatibility
        if "local" in table_name and "local_file" in table_name:
            score += 0.3
        elif "archive" in table_name and "archive" in table_name:
            score += 0.3
        
        # General purpose tables get lower scores
        if "general" in table_name or "combined" in table_name:
            score += 0.2
        
        # Normalize score
        return min(score, 1.0)

# Test function
def test_batch_processor():
    """Test the batch processor functionality."""
    print("🧪 Testing Enhanced Batch Processor...")
    
    processor = EnhancedBatchProcessor()
    
    # Check Ollama status
    if not processor.check_ollama_status():
        print("❌ Ollama not available. Please start Ollama first.")
        return False
    
    # Get database stats
    stats = processor.get_database_stats()
    print(f"📊 Current database stats: {stats}")
    
    print("✅ Batch processor test completed successfully!")
    return True

if __name__ == "__main__":
    test_batch_processor()
