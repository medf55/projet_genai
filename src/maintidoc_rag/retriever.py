"""Retriever multimodal avec fusion Reciprocal Rank Fusion (RRF) sur PGVector."""

from __future__ import annotations

from pathlib import Path

from maintidoc_rag.models import RetrievedItem
from maintidoc_rag.vector_store import PGVectorMultimodalStore
from maintidoc_rag.vision import CLIPVisualEncoder


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedItem]],
    k_rrf: int = 60,
    top_n: int = 6,
) -> list[RetrievedItem]:
    """Fusionne plusieurs listes classées via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    best_item: dict[str, RetrievedItem] = {}

    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            key = f"{item.source_pdf}:{item.element_id or item.id}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
            if key not in best_item:
                best_item[key] = item
            else:
                # Préfère l'item contenant le chemin d'image ou une description complète
                existing = best_item[key]
                if not existing.metadata.get("image_path") and item.metadata.get("image_path"):
                    best_item[key] = item
                elif not existing.metadata.get("clip_tags") and item.metadata.get("clip_tags"):
                    merged_meta = {**item.metadata, **existing.metadata}
                    merged_meta["clip_tags"] = item.metadata.get("clip_tags", [])
                    best_item[key] = existing.model_copy(update={"metadata": merged_meta})

    ordered_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    fused: list[RetrievedItem] = []
    for key in ordered_keys[:top_n]:
        item = best_item[key]
        fused.append(item.model_copy(update={"score": round(scores[key], 5)}))
    return fused


class MultimodalRetriever:
    """Orchestre la recherche sémantique texte (BGE-M3), tableaux et images (CLIP + RRF)."""

    def __init__(
        self,
        store: PGVectorMultimodalStore,
        clip_encoder: CLIPVisualEncoder,
    ) -> None:
        self.store = store
        self.clip_encoder = clip_encoder

    def search_text(
        self,
        query: str,
        k: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche les meilleurs passages textuels dans PGVector."""
        return self.store.query_text_nodes(
            query=query,
            k=k,
            modality="texte",
            document_id=document_id,
        )

    def search_tables(
        self,
        query: str,
        k: int = 3,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche les tableaux Markdown pertinents dans PGVector."""
        return self.store.query_text_nodes(
            query=query,
            k=k,
            modality="tableau",
            document_id=document_id,
        )

    def search_images(
        self,
        query_text: str | None = None,
        query_image_path: str | Path | None = None,
        k: int = 3,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche des images via RRF entre CLIP (visuel) et BGE-M3 (descriptions)."""
        ranked_lists: list[list[RetrievedItem]] = []
        fetch_k = max(k * 2, 6)

        if query_image_path is not None:
            img_vec = self.clip_encoder.encode_image(query_image_path)
            ranked_lists.append(
                self.store.query_clip_images(
                    query_embedding=img_vec,
                    k=fetch_k,
                    document_id=document_id,
                )
            )

        if query_text and query_text.strip():
            # CLIP peut être limité à 77 tokens BPE : on garde les 220 premiers caractères
            clip_text_vec = self.clip_encoder.encode_text(query_text.strip()[:220])
            ranked_lists.append(
                self.store.query_clip_images(
                    query_embedding=clip_text_vec,
                    k=fetch_k,
                    document_id=document_id,
                )
            )
            ranked_lists.append(
                self.store.query_text_nodes(
                    query=query_text.strip(),
                    k=fetch_k,
                    modality="image_description",
                    document_id=document_id,
                )
            )

        if not ranked_lists:
            return []
        return reciprocal_rank_fusion(ranked_lists, top_n=k)

    def search_hybrid(
        self,
        query_text: str,
        query_image_path: str | Path | None = None,
        k: int = 6,
        document_id: str | None = None,
    ) -> list[RetrievedItem]:
        """Recherche hybride équilibrée (texte + tableaux + images via RRF)."""
        text_hits = self.search_text(query=query_text, k=max(3, k), document_id=document_id)
        table_hits = self.search_tables(query=query_text, k=max(2, k // 2), document_id=document_id)
        image_hits = self.search_images(
            query_text=query_text,
            query_image_path=query_image_path,
            k=max(2, k // 2),
            document_id=document_id,
        )
        return reciprocal_rank_fusion([text_hits, table_hits, image_hits], top_n=k)
