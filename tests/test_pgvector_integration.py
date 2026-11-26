"""Tests d'intégration PostgreSQL / PGVector avec LlamaIndex + BGE-M3 + CLIP."""

from __future__ import annotations

from pathlib import Path

import pytest

from maintidoc_rag.config import PROJECT_ROOT, get_settings
from maintidoc_rag.ingestion import MultimodalPDFReader
from maintidoc_rag.retriever import MultimodalRetriever
from maintidoc_rag.vector_store import PGVectorMultimodalStore
from maintidoc_rag.vision import CLIPVisualEncoder


def test_pgvector_health_and_roundtrip(tmp_path: Path) -> None:
    """Vérifie la santé de PGVector, l'indexation idempotente et la recherche cosinus."""
    settings = get_settings()
    store = PGVectorMultimodalStore(settings, load_embed_model=False)
    ok, msg = store.health_check()
    if not ok:
        pytest.skip(f"PGVector non disponible pour le test d'intégration : {msg}")

    # Utilise un jeu de tables dédié pour ne pas perturber le corpus principal
    test_settings = settings.model_copy(
        update={
            "text_table_name": "maintidoc_test_text_nodes",
            "clip_table_name": "maintidoc_test_clip_images",
            "documents_table_name": "maintidoc_test_documents",
        }
    )
    test_store = PGVectorMultimodalStore(test_settings, load_embed_model=True)
    clip_encoder = CLIPVisualEncoder(
        model_name=test_settings.clip_model_name,
        pretrained=test_settings.clip_pretrained,
    )
    reader = MultimodalPDFReader(chunk_size=512, chunk_overlap=64)
    bundle = reader.parse_pdf(
        pdf_path=PROJECT_ROOT / "attention is all you need.pdf",
        clip_encoder=clip_encoder,
        extracted_root=tmp_path,
    )

    try:
        info1, reindexed1 = test_store.index_pdf_bundle(bundle, clip_encoder, force=True)
        assert reindexed1 is True
        assert info1.num_pages == 11
        assert info1.num_images == 3

        # Idempotence : sans force=True, pas de réindexation
        info2, reindexed2 = test_store.index_pdf_bundle(bundle, clip_encoder, force=False)
        assert reindexed2 is False
        assert info2.document_id == info1.document_id

        stats = test_store.get_stats()
        assert stats["documents"] == 1
        assert stats["clip_images"] == 3
        assert stats["texte"] == info1.num_text_chunks
        assert stats["tableau"] == info1.num_tables
        assert stats["image_description"] == 3

        retriever = MultimodalRetriever(store=test_store, clip_encoder=clip_encoder)
        txt_hits = retriever.search_text("Scaled Dot-Product Attention encoder decoder", k=3)
        assert len(txt_hits) >= 1
        assert txt_hits[0].modality == "texte"

        tab_hits = retriever.search_tables("WMT 2014 English-to-German BLEU", k=2)
        assert len(tab_hits) >= 1
        assert tab_hits[0].modality == "tableau"

        img_hits = retriever.search_images(query_text="Transformer model architecture Figure 1", k=2)
        assert len(img_hits) >= 1
        assert any(Path(h.metadata.get("image_path", "")).is_file() for h in img_hits)
    finally:
        test_store.delete_document(bundle.document_id)
