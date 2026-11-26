"""Tests unitaires d'extraction multimodale PDF avec LlamaIndex (texte, tableaux, images)."""

from __future__ import annotations

from pathlib import Path

from maintidoc_rag.config import PROJECT_ROOT
from maintidoc_rag.ingestion import MultimodalPDFReader


def test_parse_attention_pdf_multimodal(tmp_path: Path) -> None:
    """Vérifie que l'article de référence produit textes, tableaux et figures dédupliquées."""
    pdf_path = PROJECT_ROOT / "attention is all you need.pdf"
    assert pdf_path.is_file()

    reader = MultimodalPDFReader(chunk_size=512, chunk_overlap=64)
    bundle = reader.parse_pdf(
        pdf_path=pdf_path,
        clip_encoder=None,
        extracted_root=tmp_path,
    )

    assert bundle.source_pdf == "attention is all you need.pdf"
    assert bundle.num_pages == 11
    assert len(bundle.llama_text_nodes) >= 20
    distinct_pages = {int(n.metadata["page"]) for n in bundle.llama_text_nodes}
    assert len(distinct_pages) >= 8
    assert len(bundle.tables) >= 3
    assert len(bundle.llama_table_nodes) == len(bundle.tables)
    assert len(bundle.images) == 3
    assert len(bundle.llama_image_desc_nodes) == 3

    # Vérifie que les tableaux Markdown sont bien formés et contiennent des données clés
    all_tables_md = "\n".join(t.markdown for t in bundle.tables)
    assert "|" in all_tables_md
    assert "28.4" in all_tables_md or "BLEU" in all_tables_md or "Complexity" in all_tables_md

    # Vérifie que les 3 figures extraites existent sur disque et portent des métadonnées valides
    for img in bundle.images:
        img_file = Path(img.image_path)
        assert img_file.is_file()
        assert img.width >= 60 and img.height >= 60
        assert img.page in (3, 4)
        assert img.description
