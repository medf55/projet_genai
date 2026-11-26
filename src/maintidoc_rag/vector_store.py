"""Stockage vectoriel PostgreSQL / PGVector intégré avec LlamaIndex et CLIP."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg2
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.vector_stores import (
    ExactMatchFilter,
    FilterCondition,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from pgvector.psycopg2 import register_vector
from psycopg2.extras import RealDictCursor

from maintidoc_rag.config import Settings
from maintidoc_rag.models import IndexedDocumentInfo, ParsedPDFBundle, RetrievedItem
from maintidoc_rag.vision import CLIPVisualEncoder


def _build_hf_embedding(model_name: str) -> HuggingFaceEmbedding:
    """Construit l'encodeur LlamaIndex en réutilisant le cache local Hugging Face."""
    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hf_hub_cache / f"models--{model_name.replace('/', '--')}" / "snapshots"
    resolved_target = model_name
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir(), reverse=True):
            if snap.is_dir() and (snap / "config.json").is_file() and (
                (snap / "pytorch_model.bin").is_file() or (snap / "model.safetensors").is_file()
            ):
                resolved_target = str(snap)
                break
    return HuggingFaceEmbedding(
        model_name=resolved_target,
        cache_folder=str(hf_hub_cache),
        normalize=True,
    )


class PGVectorMultimodalStore:
    """Gère le stockage multimodal PGVector (nœuds LlamaIndex BGE-M3 + images CLIP)."""

    def __init__(
        self,
        settings: Settings,
        load_embed_model: bool = True,
    ) -> None:
        self.settings = settings
        self.pg_vector_table = f"data_{settings.text_table_name}"
        self._embed_model: HuggingFaceEmbedding | None = None
        if load_embed_model:
            self._embed_model = _build_hf_embedding(settings.text_embedding_model)

        self._pg_store = PGVectorStore.from_params(
            database=settings.postgres_db,
            host=settings.postgres_host,
            password=settings.postgres_password,
            port=str(settings.postgres_port),
            user=settings.postgres_user,
            table_name=settings.text_table_name,
            embed_dim=settings.text_embedding_dim,
            perform_setup=True,
        )
        # Force l'initialisation immédiate de la table LlamaIndex PGVector
        self._pg_store._initialize()
        self._ensure_auxiliary_tables()

    @property
    def embed_model(self) -> HuggingFaceEmbedding:
        """Retourne l'encodeur d'embeddings textuels LlamaIndex (chargé à la demande)."""
        if self._embed_model is None:
            self._embed_model = _build_hf_embedding(self.settings.text_embedding_model)
        return self._embed_model

    def _connect(self):
        """Ouvre une connexion psycopg2 enregistrée pour pgvector."""
        conn = psycopg2.connect(self.settings.postgres_dsn)
        register_vector(conn)
        return conn

    def _ensure_auxiliary_tables(self) -> None:
        """Crée les tables auxiliaires `maintidoc_documents` et `maintidoc_clip_images`."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.settings.documents_table_name} (
                    document_id TEXT PRIMARY KEY,
                    source_pdf TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL,
                    num_pages INT NOT NULL,
                    num_text_chunks INT NOT NULL,
                    num_tables INT NOT NULL,
                    num_images INT NOT NULL,
                    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.settings.clip_table_name} (
                    image_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES {self.settings.documents_table_name}(document_id) ON DELETE CASCADE,
                    source_pdf TEXT NOT NULL,
                    page INT NOT NULL,
                    element_id TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    width INT NOT NULL,
                    height INT NOT NULL,
                    caption_pdf TEXT NOT NULL DEFAULT '',
                    clip_tags JSONB NOT NULL DEFAULT '[]'::jsonb,
                    description TEXT NOT NULL DEFAULT '',
                    embedding vector({self.settings.clip_embedding_dim}) NOT NULL
                );
                """
            )
            conn.commit()

    def health_check(self) -> tuple[bool, str]:
        """Vérifie la connexion PostgreSQL et la présence de l'extension pgvector."""
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                row = cur.fetchone()
                if not row:
                    return False, "Extension pgvector absente"
                return True, f"PostgreSQL + pgvector v{row[0]} opérationnels"
        except Exception as exc:
            return False, str(exc)

    def get_document(self, document_id: str) -> IndexedDocumentInfo | None:
        """Retourne les informations d'un document déjà indexé s'il existe."""
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT document_id, source_pdf, pdf_sha256, num_pages,
                       num_text_chunks, num_tables, num_images, indexed_at
                FROM {self.settings.documents_table_name}
                WHERE document_id = %s;
                """,
                (document_id,),
            )
            row = cur.fetchone()
            return IndexedDocumentInfo(**dict(row)) if row else None

    def delete_document(self, document_id: str) -> None:
        """Supprime tous les vecteurs et métadonnées associés à un `document_id`."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                DELETE FROM {self.pg_vector_table}
                WHERE metadata_->>'document_id' = %s
                   OR metadata_->>'corpus_doc_id' = %s
                   OR node_id LIKE %s;
                """,
                (document_id, document_id, f"{document_id}:%"),
            )
            cur.execute(
                f"DELETE FROM {self.settings.documents_table_name} WHERE document_id = %s;",
                (document_id,),
            )
            conn.commit()

    def index_pdf_bundle(
        self,
        bundle: ParsedPDFBundle,
        clip_encoder: CLIPVisualEncoder,
        force: bool = False,
    ) -> tuple[IndexedDocumentInfo, bool]:
        """Indexe un `ParsedPDFBundle` dans PGVector de façon idempotente.

        Retourne `(IndexedDocumentInfo, reindexed: bool)`.
        """
        existing = self.get_document(bundle.document_id)
        if existing and existing.pdf_sha256 == bundle.pdf_sha256 and not force:
            return existing, False

        self.delete_document(bundle.document_id)

        now = datetime.now(timezone.utc)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.settings.documents_table_name}
                    (document_id, source_pdf, pdf_sha256, num_pages, num_text_chunks, num_tables, num_images, indexed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    bundle.document_id,
                    bundle.source_pdf,
                    bundle.pdf_sha256,
                    bundle.num_pages,
                    len(bundle.llama_text_nodes),
                    len(bundle.llama_table_nodes),
                    len(bundle.images),
                    now,
                ),
            )
            conn.commit()

        # Indexation LlamaIndex + BGE-M3 dans PGVectorStore
        all_nodes = (
            bundle.llama_text_nodes
            + bundle.llama_table_nodes
            + bundle.llama_image_desc_nodes
        )
        if all_nodes:
            storage_context = StorageContext.from_defaults(vector_store=self._pg_store)
            VectorStoreIndex(
                nodes=all_nodes,
                storage_context=storage_context,
                embed_model=self.embed_model,
                show_progress=False,
            )

        # Indexation des vecteurs visuels CLIP dans maintidoc_clip_images
        if bundle.images:
            embeddings = clip_encoder.encode_images([img.image_path for img in bundle.images])
            with self._connect() as conn, conn.cursor() as cur:
                for img, vec in zip(bundle.images, embeddings):
                    cur.execute(
                        f"""
                        INSERT INTO {self.settings.clip_table_name}
                            (image_id, document_id, source_pdf, page, element_id, image_path,
                             width, height, caption_pdf, clip_tags, description, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::vector);
                        """,
                        (
                            img.image_id,
                            bundle.document_id,
                            img.source_pdf,
                            img.page,
                            img.element_id,
                            img.image_path,
                            img.width,
                            img.height,
                            img.caption_pdf,
                            json.dumps(img.clip_tags, ensure_ascii=False),
                            img.description,
                            vec,
                        ),
                    )
                conn.commit()

        info = IndexedDocumentInfo(
            document_id=bundle.document_id,
            source_pdf=bundle.source_pdf,
            pdf_sha256=bundle.pdf_sha256,
            num_pages=bundle.num_pages,
            num_text_chunks=len(bundle.llama_text_nodes),
            num_tables=len(bundle.llama_table_nodes),
            num_images=len(bundle.images),
            indexed_at=now,
        )
        return info, True

    def query_text_nodes(
        self,
        query: str,
        k: int = 5,
        modality: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche sémantique dans PGVector via LlamaIndex (`BAAI/bge-m3`)."""
        query_vec = self.embed_model.get_query_embedding(query)
        filters_list = []
        if modality:
            filters_list.append(ExactMatchFilter(key="modality", value=modality))
        if document_id:
            filters_list.append(ExactMatchFilter(key="document_id", value=document_id))

        filters = (
            MetadataFilters(filters=filters_list, condition=FilterCondition.AND)
            if filters_list
            else None
        )
        vs_query = VectorStoreQuery(
            query_embedding=query_vec,
            similarity_top_k=k,
            filters=filters,
        )
        result = self._pg_store.query(vs_query)
        items: list[RetrievedItem] = []
        nodes = result.nodes or []
        similarities = result.similarities or [0.0] * len(nodes)

        for node, sim in zip(nodes, similarities):
            meta = dict(node.metadata or {})
            items.append(
                RetrievedItem(
                    id=str(node.node_id),
                    modality=str(meta.get("modality", "texte")),  # type: ignore[arg-type]
                    source_pdf=str(meta.get("source_pdf", "")),
                    page=int(meta.get("page", -1)),
                    element_id=str(meta.get("element_id", "")),
                    content=node.get_content(),
                    score=round(float(sim), 4),
                    metadata=meta,
                )
            )
        return items

    def query_clip_images(
        self,
        query_embedding: list[float],
        k: int = 3,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche par similarité cosinus CLIP dans `maintidoc_clip_images`."""
        where_clause = "WHERE document_id = %s" if document_id else ""
        params: list[Any] = [query_embedding]
        if document_id:
            params.append(document_id)
        params.extend([query_embedding, k])

        sql = f"""
            SELECT image_id, document_id, source_pdf, page, element_id, image_path,
                   width, height, caption_pdf, clip_tags, description,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM {self.settings.clip_table_name}
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        items: list[RetrievedItem] = []
        for row in rows:
            items.append(
                RetrievedItem(
                    id=str(row["image_id"]),
                    modality="image_clip",
                    source_pdf=str(row["source_pdf"]),
                    page=int(row["page"]),
                    element_id=str(row["element_id"]),
                    content=str(row["description"]),
                    score=round(float(row["similarity"]), 4),
                    metadata={
                        "document_id": row["document_id"],
                        "image_path": row["image_path"],
                        "width": row["width"],
                        "height": row["height"],
                        "caption_pdf": row["caption_pdf"],
                        "clip_tags": row["clip_tags"],
                    },
                )
            )
        return items

    def list_documents(self) -> list[IndexedDocumentInfo]:
        """Liste tous les documents indexés par ordre décroissant de date."""
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT document_id, source_pdf, pdf_sha256, num_pages,
                       num_text_chunks, num_tables, num_images, indexed_at
                FROM {self.settings.documents_table_name}
                ORDER BY indexed_at DESC;
                """
            )
            return [IndexedDocumentInfo(**dict(r)) for r in cur.fetchall()]

    def get_stats(self) -> dict[str, int]:
        """Retourne les compteurs globaux de la base PGVector par modalité."""
        stats = {
            "documents": 0,
            "texte": 0,
            "tableau": 0,
            "image_description": 0,
            "clip_images": 0,
            "total_text_nodes": 0,
        }
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.settings.documents_table_name};")
            stats["documents"] = int(cur.fetchone()[0])

            cur.execute(
                f"""
                SELECT COALESCE(metadata_->>'modality', 'texte') AS modality, COUNT(*)
                FROM {self.pg_vector_table}
                GROUP BY 1;
                """
            )
            for mod, cnt in cur.fetchall():
                if mod in stats:
                    stats[mod] = int(cnt)
                stats["total_text_nodes"] += int(cnt)

            cur.execute(f"SELECT COUNT(*) FROM {self.settings.clip_table_name};")
            stats["clip_images"] = int(cur.fetchone()[0])
        return stats

    def list_images(self, document_id: str | None = None) -> list[dict[str, Any]]:
        """Retourne toutes les images indexées avec leurs métadonnées CLIP."""
        where_clause = "WHERE document_id = %s" if document_id else ""
        params = (document_id,) if document_id else ()
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT image_id, document_id, source_pdf, page, element_id, image_path,
                       width, height, caption_pdf, clip_tags, description
                FROM {self.settings.clip_table_name}
                {where_clause}
                ORDER BY source_pdf, page, element_id;
                """,
                params,
            )
            return [dict(r) for r in cur.fetchall()]

    def list_tables(self, document_id: str | None = None) -> list[dict[str, Any]]:
        """Retourne les tableaux indexés depuis la table PGVector LlamaIndex."""
        clauses = ["metadata_->>'modality' = 'tableau'"]
        params: list[Any] = []
        if document_id:
            clauses.append("metadata_->>'document_id' = %s")
            params.append(document_id)
        where_sql = "WHERE " + " AND ".join(clauses)
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT node_id, text, metadata_
                FROM {self.pg_vector_table}
                {where_sql}
                ORDER BY (metadata_->>'page')::int, metadata_->>'element_id';
                """,
                params,
            )
            return [dict(r) for r in cur.fetchall()]

    def list_text_samples(
        self,
        document_id: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Retourne un échantillon de chunks textuels stockés dans PGVector."""
        clauses = ["metadata_->>'modality' = 'texte'"]
        params: list[Any] = []
        if document_id:
            clauses.append("metadata_->>'document_id' = %s")
            params.append(document_id)
        params.append(limit)
        where_sql = "WHERE " + " AND ".join(clauses)
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT node_id, text, metadata_
                FROM {self.pg_vector_table}
                {where_sql}
                ORDER BY (metadata_->>'page')::int, metadata_->>'element_id'
                LIMIT %s;
                """,
                params,
            )
            return [dict(r) for r in cur.fetchall()]
