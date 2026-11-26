"""Pipeline d'extraction et de découpage multimodal PDF basé sur LlamaIndex."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document, NodeRelationship, RelatedNodeInfo, TextNode
from PIL import Image

from maintidoc_rag.models import ExtractedImage, ExtractedTable, ParsedPDFBundle
from maintidoc_rag.vision import CLIPVisualEncoder, ImageDescriptionGenerator


def compute_sha256(file_path: Path) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'un fichier."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slugify(name: str) -> str:
    """Normalise un nom de fichier en identifiant sûr pour les chemins et IDs."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return cleaned[:48] or "document"


def _clean_text(text: str) -> str:
    """Nettoie les retours à la ligne excessifs et caractères nuls d'une page PDF."""
    text = text.replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _extract_captions(page_text: str, prefix: str) -> list[str]:
    """Extrait les légendes de type 'Figure X: ...' ou 'Table X: ...' d'une page."""
    pattern = re.compile(
        rf"({prefix}\s+\d+\s*[:.].*?)(?=\n\s*\n|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    captions: list[str] = []
    for match in pattern.finditer(page_text):
        cap = re.sub(r"\s+", " ", match.group(1)).strip()
        if cap:
            captions.append(cap[:320])
    return captions


def _matrix_to_markdown(rows: list[list[Any]]) -> str:
    """Convertit une matrice de cellules en tableau Markdown valide."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [
            re.sub(r"\s+", " ", str(cell or "")).replace("|", "\\|").strip()
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return ""

    num_cols = max(len(r) for r in cleaned_rows)
    if num_cols < 2:
        return ""

    normalized = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * num_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, separator, *body])


def _regex_sentence_tokenizer(text: str) -> list[str]:
    """Découpe en phrases par regex sans dépendre de `nltk.pathsec` sous Windows."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


class MultimodalPDFReader(BaseReader):
    """Lecteur LlamaIndex extrayant textes, tableaux et images d'un document PDF."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_image_dim: int = 60,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_image_dim = min_image_dim
        self._splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_tokenizer_fn=_regex_sentence_tokenizer,
        )
        self._desc_generator = ImageDescriptionGenerator()

    def load_data(
        self,
        file: Path,
        extra_info: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Charge les pages textuelles d'un PDF au format `Document` LlamaIndex."""
        pdf_path = Path(file)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF introuvable : {pdf_path.resolve()}")

        pdf_sha = compute_sha256(pdf_path)
        doc_id = f"{_slugify(pdf_path.stem)}_{pdf_sha[:8]}"
        documents: list[Document] = []

        with pymupdf.open(pdf_path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                cleaned = _clean_text(page.get_text("text"))
                if not cleaned:
                    continue
                metadata: dict[str, Any] = {
                    "document_id": doc_id,
                    "corpus_doc_id": doc_id,
                    "source_pdf": pdf_path.name,
                    "pdf_sha256": pdf_sha,
                    "page": page_idx,
                    "modality": "texte",
                }
                if extra_info:
                    metadata.update(extra_info)
                documents.append(
                    Document(
                        id_=f"{doc_id}:page_{page_idx}",
                        text=cleaned,
                        metadata=metadata,
                        excluded_embed_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id"],
                        excluded_llm_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id"],
                    )
                )
        return documents

    def _extract_tables_for_page(
        self,
        pymupdf_page: pymupdf.Page,
        plumber_page: Any | None,
        page_num: int,
        page_text: str,
        doc_id: str,
        source_pdf: str,
    ) -> list[ExtractedTable]:
        """Extrait les tableaux via PyMuPDF avec repli pdfplumber si besoin."""
        captions = _extract_captions(page_text, "Table")
        matrices: list[list[list[Any]]] = []

        try:
            found = pymupdf_page.find_tables()
            for tab in found.tables:
                data = tab.extract()
                if data and len(data) >= 2:
                    matrices.append(data)
        except Exception:
            pass

        if not matrices and plumber_page is not None and re.search(r"\bTable\s+\d+", page_text):
            try:
                for p_tab in plumber_page.extract_tables() or []:
                    if p_tab and len(p_tab) >= 2:
                        matrices.append(p_tab)
            except Exception:
                pass

        extracted: list[ExtractedTable] = []
        for idx, matrix in enumerate(matrices, start=1):
            markdown = _matrix_to_markdown(matrix)
            if not markdown:
                continue
            caption = captions[idx - 1] if idx - 1 < len(captions) else (captions[0] if captions else "")
            num_cols = max(len(r) for r in matrix)
            extracted.append(
                ExtractedTable(
                    element_id=f"table_p{page_num}_{idx}",
                    page=page_num,
                    table_index=idx,
                    markdown=markdown,
                    rows=len(matrix),
                    cols=num_cols,
                    caption=caption,
                    source_pdf=source_pdf,
                )
            )
        return extracted

    def parse_pdf(
        self,
        pdf_path: str | Path,
        clip_encoder: CLIPVisualEncoder | None = None,
        extracted_root: str | Path | None = None,
    ) -> ParsedPDFBundle:
        """Analyse un PDF et produit les nœuds LlamaIndex (texte, tableaux, descriptions d'images)."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF introuvable : {path.resolve()}")

        pdf_sha = compute_sha256(path)
        doc_id = f"{_slugify(path.stem)}_{pdf_sha[:8]}"
        images_dir = (
            Path(extracted_root) / doc_id / "images"
            if extracted_root
            else path.parent / "data" / "extracted" / doc_id / "images"
        )
        images_dir.mkdir(parents=True, exist_ok=True)

        # 1. Extraction texte & découpage LlamaIndex SentenceSplitter
        page_docs = self.load_data(path)
        llama_text_nodes: list[TextNode] = []
        raw_nodes = self._splitter.get_nodes_from_documents(page_docs)
        per_page_counter: dict[int, int] = {}
        for node in raw_nodes:
            page_num = int(node.metadata.get("page", 0))
            per_page_counter[page_num] = per_page_counter.get(page_num, 0) + 1
            elem_id = f"text_p{page_num}_{per_page_counter[page_num]}"
            node.metadata["element_id"] = elem_id
            node.metadata["modality"] = "texte"
            node.id_ = f"{doc_id}:{elem_id}"
            llama_text_nodes.append(
                TextNode(
                    id_=node.id_,
                    text=node.get_content(),
                    metadata=dict(node.metadata),
                    relationships={
                        NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id),
                    },
                    excluded_embed_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id", "element_id"],
                    excluded_llm_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id"],
                )
            )

        # 2. Extraction tableaux & images page par page
        tables: list[ExtractedTable] = []
        images: list[ExtractedImage] = []
        llama_table_nodes: list[TextNode] = []
        llama_image_desc_nodes: list[TextNode] = []

        seen_xrefs: set[int] = set()
        seen_img_hashes: set[str] = set()

        with pymupdf.open(path) as pdf_doc, pdfplumber.open(path) as plumber_doc:
            num_pages = len(pdf_doc)
            for page_idx in range(num_pages):
                page_num = page_idx + 1
                fitz_page = pdf_doc[page_idx]
                plumber_page = plumber_doc.pages[page_idx] if page_idx < len(plumber_doc.pages) else None
                page_text = _clean_text(fitz_page.get_text("text"))

                # Tableaux
                page_tables = self._extract_tables_for_page(
                    fitz_page, plumber_page, page_num, page_text, doc_id, path.name
                )
                for tab in page_tables:
                    tables.append(tab)
                    table_text = (
                        f"{tab.caption}\n\n{tab.markdown}".strip()
                        if tab.caption
                        else f"Tableau extrait de {path.name} (page {page_num}) :\n\n{tab.markdown}"
                    )
                    llama_table_nodes.append(
                        TextNode(
                            id_=f"{doc_id}:{tab.element_id}",
                            text=table_text,
                            metadata={
                                "document_id": doc_id,
                                "corpus_doc_id": doc_id,
                                "source_pdf": path.name,
                                "pdf_sha256": pdf_sha,
                                "page": page_num,
                                "element_id": tab.element_id,
                                "modality": "tableau",
                                "caption": tab.caption,
                                "rows": tab.rows,
                                "cols": tab.cols,
                            },
                            relationships={
                                NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id),
                            },
                            excluded_embed_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id", "element_id"],
                            excluded_llm_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id"],
                        )
                    )

                # Images
                fig_captions = _extract_captions(page_text, "Figure")
                page_img_idx = 0
                for img_info in fitz_page.get_images(full=True):
                    xref = int(img_info[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    raw_img = pdf_doc.extract_image(xref)
                    img_bytes = raw_img.get("image")
                    if not img_bytes:
                        continue

                    img_hash = hashlib.sha256(img_bytes).hexdigest()
                    if img_hash in seen_img_hashes:
                        continue

                    width = int(raw_img.get("width", 0))
                    height = int(raw_img.get("height", 0))
                    if width < self.min_image_dim or height < self.min_image_dim:
                        continue
                    seen_img_hashes.add(img_hash)

                    page_img_idx += 1
                    elem_id = f"fig_p{page_num}_{page_img_idx}"
                    image_id = f"{doc_id}:{elem_id}"
                    out_path = images_dir / f"page_{page_num:03d}_img_{page_img_idx:02d}.png"

                    pix = pymupdf.Pixmap(img_bytes)
                    if pix.n - pix.alpha >= 4:
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    pix.save(str(out_path))
                    pix = None

                    with Image.open(out_path) as pil_img:
                        width, height = pil_img.size

                    caption = (
                        fig_captions[page_img_idx - 1]
                        if page_img_idx - 1 < len(fig_captions)
                        else (fig_captions[0] if fig_captions else "")
                    )
                    clip_tags = (
                        clip_encoder.classify_image_zero_shot(out_path, top_k=3)
                        if clip_encoder is not None
                        else []
                    )
                    context_snippet = page_text[:450] if caption else ""
                    description = self._desc_generator.generate_description(
                        source_pdf=path.name,
                        page=page_num,
                        width=width,
                        height=height,
                        caption_pdf=caption,
                        clip_tags=clip_tags,
                        context_snippet=context_snippet,
                    )

                    extracted_img = ExtractedImage(
                        element_id=elem_id,
                        image_id=image_id,
                        page=page_num,
                        image_index=page_img_idx,
                        image_path=str(out_path.resolve()),
                        width=width,
                        height=height,
                        sha256=img_hash,
                        caption_pdf=caption,
                        clip_tags=clip_tags,
                        description=description,
                        source_pdf=path.name,
                    )
                    images.append(extracted_img)

                    llama_image_desc_nodes.append(
                        TextNode(
                            id_=f"{doc_id}:desc_{elem_id}",
                            text=description,
                            metadata={
                                "document_id": doc_id,
                                "corpus_doc_id": doc_id,
                                "source_pdf": path.name,
                                "pdf_sha256": pdf_sha,
                                "page": page_num,
                                "element_id": elem_id,
                                "image_id": image_id,
                                "image_path": str(out_path.resolve()),
                                "modality": "image_description",
                                "caption": caption,
                            },
                            relationships={
                                NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id),
                            },
                            excluded_embed_metadata_keys=[
                                "pdf_sha256",
                                "document_id",
                                "corpus_doc_id",
                                "element_id",
                                "image_id",
                                "image_path",
                            ],
                            excluded_llm_metadata_keys=["pdf_sha256", "document_id", "corpus_doc_id"],
                        )
                    )

        return ParsedPDFBundle(
            document_id=doc_id,
            source_pdf=path.name,
            pdf_sha256=pdf_sha,
            num_pages=num_pages,
            llama_text_nodes=llama_text_nodes,
            llama_table_nodes=llama_table_nodes,
            llama_image_desc_nodes=llama_image_desc_nodes,
            tables=tables,
            images=images,
        )
