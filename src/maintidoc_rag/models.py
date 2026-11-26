"""Modèles de données Pydantic pour l'ingestion, le stockage et l'agent RAG."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from llama_index.core.schema import TextNode
from pydantic import BaseModel, ConfigDict, Field


class ExtractedTable(BaseModel):
    """Tableau structuré extrait d'une page PDF et formaté en Markdown."""

    element_id: str
    page: int
    table_index: int
    markdown: str
    rows: int
    cols: int
    caption: str = ""
    source_pdf: str


class ExtractedImage(BaseModel):
    """Image ou figure extraite d'un PDF, enrichie par CLIP."""

    element_id: str
    image_id: str
    page: int
    image_index: int
    image_path: str
    width: int
    height: int
    sha256: str
    caption_pdf: str = ""
    clip_tags: list[tuple[str, float]] = Field(default_factory=list)
    description: str = ""
    source_pdf: str


class ParsedPDFBundle(BaseModel):
    """Résultat complet de l'analyse multimodale LlamaIndex d'un document PDF."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    source_pdf: str
    pdf_sha256: str
    num_pages: int
    llama_text_nodes: list[TextNode] = Field(default_factory=list)
    llama_table_nodes: list[TextNode] = Field(default_factory=list)
    llama_image_desc_nodes: list[TextNode] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    images: list[ExtractedImage] = Field(default_factory=list)


class IndexedDocumentInfo(BaseModel):
    """Métadonnées d'un document enregistré dans PostgreSQL/PGVector."""

    document_id: str
    source_pdf: str
    pdf_sha256: str
    num_pages: int
    num_text_chunks: int
    num_tables: int
    num_images: int
    indexed_at: datetime


class RetrievedItem(BaseModel):
    """Élément retrouvé par la recherche vectorielle (texte, tableau ou image)."""

    id: str
    modality: Literal["texte", "tableau", "image_description", "image_clip"]
    source_pdf: str
    page: int
    element_id: str
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolTrace(BaseModel):
    """Trace d'un appel d'outil exécuté par l'agent LangChain/LangGraph."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output_preview: str = ""
    duration_ms: float = 0.0


class AgentResponse(BaseModel):
    """Réponse complète renvoyée à l'utilisateur (CLI ou Streamlit)."""

    question: str
    answer: str
    sources: list[RetrievedItem] = Field(default_factory=list)
    images: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    tool_traces: list[ToolTrace] = Field(default_factory=list)
    mode: Literal["agent", "direct"] = "agent"
    model_name: str = ""
    latency_s: float = 0.0
    warnings: list[str] = Field(default_factory=list)
