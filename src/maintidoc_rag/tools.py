"""Outils LangChain exposant la recherche multimodale PGVector à l'agent ReAct."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool

from maintidoc_rag.models import RetrievedItem
from maintidoc_rag.retriever import MultimodalRetriever


def _truncate(text: str, limit: int = 850) -> str:
    """Tronque proprement un extrait pour respecter la fenêtre de contexte du LLM local."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rsplit(" ", 1)[0] + " [...]"


def _serialize_items(items: list[RetrievedItem], include_image_meta: bool = False) -> list[dict[str, Any]]:
    """Formate les éléments retrouvés en JSON léger et traçable."""
    serialized: list[dict[str, Any]] = []
    for item in items:
        entry: dict[str, Any] = {
            "id": item.id,
            "modalite": item.modality,
            "source_pdf": item.source_pdf,
            "page": item.page,
            "element_id": item.element_id,
            "similarite": round(float(item.score), 4),
            "contenu": _truncate(item.content, 950 if item.modality == "tableau" else 620),
        }
        if include_image_meta:
            entry["image_path"] = item.metadata.get("image_path", "")
            entry["caption_pdf"] = item.metadata.get("caption_pdf", "")
            entry["clip_tags"] = item.metadata.get("clip_tags", [])
        serialized.append(entry)
    return serialized


def create_langchain_tools(
    retriever: MultimodalRetriever,
    document_id: str | None = None,
) -> list[BaseTool]:
    """Construit les 4 outils LangChain dédiés à l'exploration multimodale PGVector."""

    @tool
    def rechercher_texte_pdf(requete: str, k: int = 4) -> str:
        """
        Rechercher des passages textuels (définitions, architecture, méthodes, explications)
        dans les documents PDF indexés dans PGVector (embeddings BGE-M3).
        Formule une requête concise en anglais technique ou en français.
        """
        k_bounded = max(1, min(int(k), 8))
        items = retriever.search_text(query=requete, k=k_bounded, document_id=document_id)
        return json.dumps(
            {
                "outil": "rechercher_texte_pdf",
                "requete": requete,
                "nombre_resultats": len(items),
                "resultats": _serialize_items(items),
            },
            ensure_ascii=False,
        )

    @tool
    def rechercher_tableaux_pdf(requete: str, k: int = 3) -> str:
        """
        Rechercher des tableaux chiffrés (scores BLEU, hyperparamètres, complexités par couche,
        résultats comparatifs) extraits des PDF et stockés en Markdown dans PGVector.
        """
        k_bounded = max(1, min(int(k), 6))
        items = retriever.search_tables(query=requete, k=k_bounded, document_id=document_id)
        return json.dumps(
            {
                "outil": "rechercher_tableaux_pdf",
                "requete": requete,
                "nombre_resultats": len(items),
                "resultats": _serialize_items(items),
            },
            ensure_ascii=False,
        )

    @tool
    def rechercher_images_et_schemas(
        requete: str,
        chemin_image: str = "",
        k: int = 3,
    ) -> str:
        """
        Rechercher des figures, schémas et diagrammes par fusion RRF (CLIP texte/image +
        descriptions textuelles BGE-M3). Fournir `chemin_image` si une image utilisateur est jointe.
        """
        k_bounded = max(1, min(int(k), 6))
        img_arg = chemin_image.strip() or None
        items = retriever.search_images(
            query_text=requete,
            query_image_path=img_arg,
            k=k_bounded,
            document_id=document_id,
        )
        return json.dumps(
            {
                "outil": "rechercher_images_et_schemas",
                "requete": requete,
                "nombre_resultats": len(items),
                "resultats": _serialize_items(items, include_image_meta=True),
            },
            ensure_ascii=False,
        )

    @tool
    def lister_documents_indexes() -> str:
        """
        Lister les documents PDF actuellement indexés dans la base PGVector avec le nombre
        de pages, passages textuels, tableaux et images disponibles.
        """
        docs = retriever.store.list_documents()
        payload = [
            {
                "document_id": d.document_id,
                "source_pdf": d.source_pdf,
                "num_pages": d.num_pages,
                "num_text_chunks": d.num_text_chunks,
                "num_tables": d.num_tables,
                "num_images": d.num_images,
            }
            for d in docs
        ]
        return json.dumps(
            {
                "outil": "lister_documents_indexes",
                "documents": payload,
            },
            ensure_ascii=False,
        )

    return [
        rechercher_texte_pdf,
        rechercher_tableaux_pdf,
        rechercher_images_et_schemas,
        lister_documents_indexes,
    ]
