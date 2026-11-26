"""Configuration centralisée du pipeline RAG multimodal agentique (MaintiDoc Partie I)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Désactive Xet et les avertissements symlinks sous Windows pour Hugging Face
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Paramètres applicatifs chargés depuis les variables d'environnement et `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Chemins locaux
    default_pdf_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "attention is all you need.pdf"
    )
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data")
    extracted_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "extracted")
    uploads_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "uploads")

    # PostgreSQL / PGVector
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "maintidoc_rag"
    postgres_user: str = "maintidoc"
    postgres_password: str = "maintidoc_pass"
    text_table_name: str = "maintidoc_text_nodes"
    clip_table_name: str = "maintidoc_clip_images"
    documents_table_name: str = "maintidoc_documents"

    # Modèles d'embeddings open source
    text_embedding_model: str = "BAAI/bge-m3"
    text_embedding_dim: int = 1024
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    clip_embedding_dim: int = 512

    # LLM open source local via Ollama (Qwen 2.5)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_num_ctx: int = 2560
    ollama_num_predict: int = 240

    # Paramètres de découpage et budgets d'exécution
    chunk_size: int = 512
    chunk_overlap: int = 64
    max_tool_calls: int = 4
    recursion_limit: int = 14

    @property
    def postgres_dsn(self) -> str:
        """Chaîne de connexion psycopg2 pour PostgreSQL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_dsn(self) -> str:
        """Chaîne de connexion SQLAlchemy psycopg2 pour LlamaIndex PGVectorStore."""
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def ensure_directories(self) -> None:
        """Crée les répertoires de travail locaux s'ils n'existent pas."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Charge `.env` (sans écraser l'environnement) et retourne `Settings`."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    settings = Settings()
    settings.ensure_directories()
    return settings
