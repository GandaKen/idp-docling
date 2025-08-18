"""
Structured Output Models for Document Q&A System

This module defines Pydantic models that ensure consistent, structured output
from the LLM when responding to document queries.
"""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum


class ConfidenceLevel(str, Enum):
    """Confidence levels for document responses."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNSURE = "unsure"


class SourceType(str, Enum):
    """Types of document sources."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"
    CSV = "csv"
    JSON = "json"
    UNKNOWN = "unknown"


class DocumentSource(BaseModel):
    """Information about the source document."""
    filename: str = Field(..., description="Name of the source document")
    file_type: SourceType = Field(..., description="Type of document")
    page_numbers: Optional[List[int]] = Field(None, description="Page numbers where information was found")
    chunk_id: Optional[int] = Field(None, description="Chunk identifier in the document")
    confidence: ConfidenceLevel = Field(ConfidenceLevel.MEDIUM, description="Confidence in this source")
    relevance_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Relevance score (0-1)")


class AnswerType(str, Enum):
    """Types of answers the model can provide."""
    FACTUAL = "factual"
    ANALYTICAL = "analytical"
    COMPARATIVE = "comparative"
    SUMMARIZING = "summarizing"
    INSTRUCTIVE = "instructive"
    OPINION = "opinion"


class StructuredAnswer(BaseModel):
    """Structured answer with metadata and sources."""
    answer: str = Field(..., description="The main answer to the user's question")
    answer_type: AnswerType = Field(AnswerType.FACTUAL, description="Type of answer provided")
    confidence: ConfidenceLevel = Field(ConfidenceLevel.MEDIUM, description="Overall confidence in the answer")
    sources: List[DocumentSource] = Field(default_factory=list, description="Source documents used")
    key_points: List[str] = Field(default_factory=list, description="Key points from the answer")
    limitations: Optional[str] = Field(None, description="Any limitations or caveats")
    related_topics: List[str] = Field(default_factory=list, description="Related topics for further exploration")


class DocumentSummary(BaseModel):
    """Summary of a document or document section."""
    title: str = Field(..., description="Title or main topic")
    summary: str = Field(..., description="Concise summary")
    key_topics: List[str] = Field(default_factory=list, description="Key topics covered")
    document_type: SourceType = Field(..., description="Type of document")
    page_count: Optional[int] = Field(None, description="Number of pages")
    word_count: Optional[int] = Field(None, description="Approximate word count")


class ComparisonResult(BaseModel):
    """Result of comparing multiple documents or concepts."""
    comparison_topic: str = Field(..., description="What is being compared")
    similarities: List[str] = Field(default_factory=list, description="Similarities found")
    differences: List[str] = Field(default_factory=list, description="Differences found")
    conclusion: str = Field(..., description="Overall conclusion of the comparison")
    sources: List[DocumentSource] = Field(default_factory=list, description="Sources used for comparison")


class AnalysisResult(BaseModel):
    """Result of document analysis."""
    analysis_type: str = Field(..., description="Type of analysis performed")
    findings: List[str] = Field(default_factory=list, description="Key findings")
    insights: List[str] = Field(default_factory=list, description="Insights derived")
    recommendations: List[str] = Field(default_factory=list, description="Recommendations based on analysis")
    confidence: ConfidenceLevel = Field(ConfidenceLevel.MEDIUM, description="Confidence in the analysis")


class StructuredResponse(BaseModel):
    """Main structured response model."""
    query: str = Field(..., description="Original user query")
    answer: StructuredAnswer = Field(..., description="Structured answer")
    summary: Optional[DocumentSummary] = Field(None, description="Document summary if requested")
    comparison: Optional[ComparisonResult] = Field(None, description="Comparison result if requested")
    analysis: Optional[AnalysisResult] = Field(None, description="Analysis result if requested")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
    
    @validator('metadata', pre=True, always=True)
    def set_metadata(cls, v):
        """Ensure metadata is always a dict."""
        if v is None:
            return {}
        return v


class ErrorResponse(BaseModel):
    """Structured error response."""
    error_type: str = Field(..., description="Type of error")
    error_message: str = Field(..., description="Human-readable error message")
    error_code: Optional[str] = Field(None, description="Error code if applicable")
    suggestions: List[str] = Field(default_factory=list, description="Suggestions to resolve the error")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")


class SearchResult(BaseModel):
    """Result of document search."""
    query: str = Field(..., description="Search query")
    results: List[DocumentSource] = Field(default_factory=list, description="Search results")
    total_found: int = Field(0, description="Total number of results found")
    search_time: float = Field(0.0, description="Search time in seconds")
    filters_applied: Dict[str, Any] = Field(default_factory=dict, description="Filters applied to search")


# Specialized response models for different query types
class FactualQueryResponse(StructuredResponse):
    """Response for factual questions."""
    answer: StructuredAnswer = Field(..., description="Factual answer with sources")
    
    @validator('answer')
    def validate_factual_answer(cls, v):
        """Ensure factual answers have high confidence sources."""
        if v.confidence == ConfidenceLevel.LOW and not v.sources:
            raise ValueError("Factual answers should have reliable sources")
        return v


class AnalyticalQueryResponse(StructuredResponse):
    """Response for analytical questions."""
    analysis: AnalysisResult = Field(..., description="Analysis result")
    answer: StructuredAnswer = Field(..., description="Analytical answer")


class ComparativeQueryResponse(StructuredResponse):
    """Response for comparative questions."""
    comparison: ComparisonResult = Field(..., description="Comparison result")
    answer: StructuredAnswer = Field(..., description="Comparative answer")


class SummaryQueryResponse(StructuredResponse):
    """Response for summary requests."""
    summary: DocumentSummary = Field(..., description="Document summary")
    answer: StructuredAnswer = Field(..., description="Summary answer")


# Utility functions for creating structured prompts
def create_structured_prompt(query: str, context: str, response_type: str = "general") -> str:
    """Create a structured prompt that enforces the response schema."""
    
    base_prompt = f"""
You are a document Q&A assistant. Answer the following question based on the provided context.

CONTEXT:
{context}

USER QUERY:
{query}

IMPORTANT: You must respond in the following JSON structure. Do not include any text outside the JSON.

{{
    "query": "{query}",
    "answer": {{
        "answer": "Your main answer here",
        "answer_type": "factual|analytical|comparative|summarizing|instructive|opinion",
        "confidence": "high|medium|low|unsure",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf|docx|txt|html|csv|json|unknown",
                "page_numbers": [1, 2, 3],
                "chunk_id": 1,
                "confidence": "high|medium|low|unsure",
                "relevance_score": 0.95
            }}
        ],
        "key_points": ["point 1", "point 2", "point 3"],
        "limitations": "Any limitations or caveats",
        "related_topics": ["topic 1", "topic 2"]
    }},
    "metadata": {{
        "response_type": "{response_type}",
        "context_length": {len(context)},
        "sources_count": 1
    }},
    "timestamp": "{datetime.now().isoformat()}"
}}

RULES:
1. Always provide the exact JSON structure above
2. Include all required fields
3. Use appropriate confidence levels based on source reliability
4. List specific page numbers and chunk IDs when available
5. Provide key points that summarize the main information
6. Include limitations if the answer has uncertainties
7. Suggest related topics for further exploration
"""
    
    return base_prompt


def create_specialized_prompt(query: str, context: str, response_model: type) -> str:
    """Create a specialized prompt for specific response types."""
    
    if response_model == FactualQueryResponse:
        return create_factual_prompt(query, context)
    elif response_model == AnalyticalQueryResponse:
        return create_analytical_prompt(query, context)
    elif response_model == ComparativeQueryResponse:
        return create_comparative_prompt(query, context)
    elif response_model == SummaryQueryResponse:
        return create_summary_prompt(query, context)
    else:
        return create_structured_prompt(query, context)


def create_factual_prompt(query: str, context: str) -> str:
    """Create a prompt specifically for factual questions."""
    return f"""
You are a factual document Q&A assistant. Answer the following question with high accuracy based on the provided context.

CONTEXT:
{context}

USER QUERY:
{query}

IMPORTANT: This is a factual question. You must:
1. Only provide information that is explicitly stated in the context
2. Use "high" confidence only when information is clearly stated
3. Use "medium" confidence when information is implied but not explicit
4. Use "low" confidence when making reasonable inferences
5. Use "unsure" when the context doesn't contain enough information

Respond in this exact JSON structure:

{{
    "query": "{query}",
    "answer": {{
        "answer": "Your factual answer here",
        "answer_type": "factual",
        "confidence": "high|medium|low|unsure",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf",
                "page_numbers": [1, 2],
                "chunk_id": 1,
                "confidence": "high",
                "relevance_score": 0.95
            }}
        ],
        "key_points": ["fact 1", "fact 2"],
        "limitations": "Any limitations or missing information",
        "related_topics": ["related topic 1", "related topic 2"]
    }},
    "metadata": {{
        "response_type": "factual",
        "context_length": {len(context)}
    }},
    "timestamp": "{datetime.now().isoformat()}"
}}
"""


def create_analytical_prompt(query: str, context: str) -> str:
    """Create a prompt specifically for analytical questions."""
    return f"""
You are an analytical document Q&A assistant. Analyze the following question based on the provided context.

CONTEXT:
{context}

USER QUERY:
{query}

IMPORTANT: This is an analytical question. You must:
1. Provide analysis and insights, not just facts
2. Identify patterns, trends, or relationships
3. Draw conclusions based on the evidence
4. Consider multiple perspectives when possible

Respond in this exact JSON structure:

{{
    "query": "{query}",
    "answer": {{
        "answer": "Your analytical answer here",
        "answer_type": "analytical",
        "confidence": "high|medium|low|unsure",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf",
                "page_numbers": [1, 2],
                "chunk_id": 1,
                "confidence": "medium",
                "relevance_score": 0.85
            }}
        ],
        "key_points": ["insight 1", "insight 2"],
        "limitations": "Analytical limitations or assumptions",
        "related_topics": ["related analysis 1", "related analysis 2"]
    }},
    "analysis": {{
        "analysis_type": "pattern_analysis|trend_analysis|comparative_analysis|causal_analysis",
        "findings": ["finding 1", "finding 2"],
        "insights": ["insight 1", "insight 2"],
        "recommendations": ["recommendation 1", "recommendation 2"],
        "confidence": "high|medium|low|unsure"
    }},
    "metadata": {{
        "response_type": "analytical",
        "context_length": {len(context)}
    }},
    "timestamp": "{datetime.now().isoformat()}"
}}
"""


def create_comparative_prompt(query: str, context: str) -> str:
    """Create a prompt specifically for comparative questions."""
    return f"""
You are a comparative document Q&A assistant. Compare the following question based on the provided context.

CONTEXT:
{context}

USER QUERY:
{query}

IMPORTANT: This is a comparative question. You must:
1. Identify what is being compared
2. Find similarities between items
3. Find differences between items
4. Provide a balanced comparison
5. Draw a conclusion

Respond in this exact JSON structure:

{{
    "query": "{query}",
    "answer": {{
        "answer": "Your comparative answer here",
        "answer_type": "comparative",
        "confidence": "high|medium|low|unsure",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf",
                "page_numbers": [1, 2],
                "chunk_id": 1,
                "confidence": "medium",
                "relevance_score": 0.85
            }}
        ],
        "key_points": ["comparison point 1", "comparison point 2"],
        "limitations": "Comparison limitations or missing data",
        "related_topics": ["related comparison 1", "related comparison 2"]
    }},
    "comparison": {{
        "comparison_topic": "What is being compared",
        "similarities": ["similarity 1", "similarity 2"],
        "differences": ["difference 1", "difference 2"],
        "conclusion": "Overall comparison conclusion",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf",
                "page_numbers": [1, 2],
                "chunk_id": 1,
                "confidence": "medium",
                "relevance_score": 0.85
            }}
        ]
    }},
    "metadata": {{
        "response_type": "comparative",
        "context_length": {len(context)}
    }},
    "timestamp": "{datetime.now().isoformat()}"
}}
"""


def create_summary_prompt(query: str, context: str) -> str:
    """Create a prompt specifically for summary requests."""
    return f"""
You are a document summarization assistant. Summarize the following content based on the provided context.

CONTEXT:
{context}

USER QUERY:
{query}

IMPORTANT: This is a summary request. You must:
1. Provide a concise but comprehensive summary
2. Identify key topics and themes
3. Maintain the original meaning and tone
4. Include important details while being concise

Respond in this exact JSON structure:

{{
    "query": "{query}",
    "answer": {{
        "answer": "Your summary answer here",
        "answer_type": "summarizing",
        "confidence": "high|medium|low|unsure",
        "sources": [
            {{
                "filename": "document_name.pdf",
                "file_type": "pdf",
                "page_numbers": [1, 2],
                "chunk_id": 1,
                "confidence": "high",
                "relevance_score": 0.95
            }}
        ],
        "key_points": ["summary point 1", "summary point 2"],
        "limitations": "Summary limitations or missing sections",
        "related_topics": ["related topic 1", "related topic 2"]
    }},
    "summary": {{
        "title": "Document title or main topic",
        "summary": "Comprehensive summary of the content",
        "key_topics": ["topic 1", "topic 2", "topic 3"],
        "document_type": "pdf|docx|txt|html|csv|json|unknown",
        "page_count": 10,
        "word_count": 5000
    }},
    "metadata": {{
        "response_type": "summary",
        "context_length": {len(context)}
    }},
    "timestamp": "{datetime.now().isoformat()}"
}}
"""


# Response validation and processing functions
def validate_llm_response(response_text: str, expected_model: type = StructuredResponse) -> Union[StructuredResponse, ErrorResponse]:
    """Validate and parse LLM response into structured format."""
    try:
        # Try to extract JSON from the response
        import json
        import re
        
        # Find JSON in the response (handle cases where LLM adds extra text)
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            data = json.loads(json_str)
            
            # Create the appropriate response model
            if expected_model == StructuredResponse:
                return StructuredResponse(**data)
            elif expected_model == FactualQueryResponse:
                return FactualQueryResponse(**data)
            elif expected_model == AnalyticalQueryResponse:
                return AnalyticalQueryResponse(**data)
            elif expected_model == ComparativeQueryResponse:
                return ComparativeQueryResponse(**data)
            elif expected_model == SummaryQueryResponse:
                return SummaryQueryResponse(**data)
            else:
                return StructuredResponse(**data)
        else:
            return ErrorResponse(
                error_type="json_parsing",
                error_message="No valid JSON found in response",
                suggestions=["Check if the LLM followed the structured format", "Verify the prompt includes JSON structure"]
            )
            
    except json.JSONDecodeError as e:
        return ErrorResponse(
            error_type="json_decode",
            error_message=f"Invalid JSON format: {str(e)}",
            suggestions=["Ensure the LLM response is valid JSON", "Check for missing quotes or brackets"]
        )
    except Exception as e:
        return ErrorResponse(
            error_type="validation",
            error_message=f"Validation error: {str(e)}",
            suggestions=["Check the response structure", "Verify all required fields are present"]
        )


def determine_response_type(query: str) -> type:
    """Determine the appropriate response type based on the query."""
    query_lower = query.lower()
    
    # Factual questions
    if any(word in query_lower for word in ['what is', 'what are', 'when', 'where', 'who', 'how many', 'how much']):
        return FactualQueryResponse
    
    # Analytical questions
    if any(word in query_lower for word in ['analyze', 'analysis', 'why', 'explain', 'interpret', 'evaluate']):
        return AnalyticalQueryResponse
    
    # Comparative questions
    if any(word in query_lower for word in ['compare', 'difference', 'similar', 'versus', 'vs', 'contrast']):
        return ComparativeQueryResponse
    
    # Summary requests
    if any(word in query_lower for word in ['summarize', 'summary', 'overview', 'brief', 'gist']):
        return SummaryQueryResponse
    
    # Default to general structured response
    return StructuredResponse
