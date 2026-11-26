"""Tests CLIP (vecteurs L2, zero-shot) et fusion Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
from pathlib import Path

from maintidoc_rag.config import PROJECT_ROOT
from maintidoc_rag.ingestion import MultimodalPDFReader
from maintidoc_rag.models import RetrievedItem
from maintidoc_rag.retriever import reciprocal_rank_fusion
from maintidoc_rag.vision import CLIPVisualEncoder


def test_clip_encoder_and_zero_shot(tmp_path: Path) -> None:
    """Vérifie la dimension 512D, la normalisation L2 et le classement zero-shot CLIP."""
    reader = MultimodalPDFReader()
    bundle = reader.parse_pdf(
        pdf_path=PROJECT_ROOT / "attention is all you need.pdf",
        clip_encoder=None,
        extracted_root=tmp_path,
    )
    first_img = Path(bundle.images[0].image_path)

    encoder = CLIPVisualEncoder()
    assert encoder.embedding_dim == 512

    img_vec = encoder.encode_image(first_img)
    txt_vec = encoder.encode_text("transformer encoder decoder architecture diagram")
    assert len(img_vec) == 512
    assert len(txt_vec) == 512

    norm_img = math.sqrt(sum(v * v for v in img_vec))
    norm_txt = math.sqrt(sum(v * v for v in txt_vec))
    assert math.isclose(norm_img, 1.0, rel_tol=1e-3)
    assert math.isclose(norm_txt, 1.0, rel_tol=1e-3)

    tags = encoder.classify_image_zero_shot(first_img, top_k=3)
    assert len(tags) == 3
    assert all(isinstance(label, str) and 0.0 <= score <= 1.0 for label, score in tags)


def test_reciprocal_rank_fusion_merges_and_keeps_image_path() -> None:
    """Vérifie que RRF fusionne plusieurs classements et conserve les métadonnées image."""
    list_clip = [
        RetrievedItem(
            id="doc:fig_p3_1",
            modality="image_clip",
            source_pdf="attention.pdf",
            page=3,
            element_id="fig_p3_1",
            content="Figure 1",
            score=0.31,
            metadata={"image_path": "/tmp/fig1.png", "clip_tags": [["Architecture", 0.9]]},
        ),
        RetrievedItem(
            id="doc:fig_p4_1",
            modality="image_clip",
            source_pdf="attention.pdf",
            page=4,
            element_id="fig_p4_1",
            content="Figure 2 left",
            score=0.28,
            metadata={"image_path": "/tmp/fig2.png"},
        ),
    ]
    list_desc = [
        RetrievedItem(
            id="doc:desc_fig_p4_1",
            modality="image_description",
            source_pdf="attention.pdf",
            page=4,
            element_id="fig_p4_1",
            content="Description détaillée",
            score=0.77,
            metadata={},
        ),
        RetrievedItem(
            id="doc:desc_fig_p3_1",
            modality="image_description",
            source_pdf="attention.pdf",
            page=3,
            element_id="fig_p3_1",
            content="Description fig 1",
            score=0.71,
            metadata={},
        ),
    ]

    fused = reciprocal_rank_fusion([list_clip, list_desc], top_n=2)
    assert len(fused) == 2
    assert all(item.metadata.get("image_path") for item in fused)
    assert fused[0].score > 0.0
