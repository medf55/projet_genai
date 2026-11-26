"""Interface en ligne de commande (CLI) pour MaintiDoc Partie I."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maintidoc_rag.agent import MaintiDocAgent
from maintidoc_rag.config import get_settings
from maintidoc_rag.ingestion import MultimodalPDFReader
from maintidoc_rag.retriever import MultimodalRetriever
from maintidoc_rag.vector_store import PGVectorMultimodalStore
from maintidoc_rag.vision import CLIPVisualEncoder


def _build_runtime(load_embed_model: bool = True):
    settings = get_settings()
    store = PGVectorMultimodalStore(settings, load_embed_model=load_embed_model)
    clip_encoder = CLIPVisualEncoder(
        model_name=settings.clip_model_name,
        pretrained=settings.clip_pretrained,
    )
    retriever = MultimodalRetriever(store=store, clip_encoder=clip_encoder)
    return settings, store, clip_encoder, retriever


def main() -> None:
    """Point d'entrée CLI `maintidoc-rag`."""
    parser = argparse.ArgumentParser(
        prog="maintidoc-rag",
        description="MaintiDoc Partie I : RAG multimodal agentique (LlamaIndex + PGVector + LangChain + Ollama).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Extraire et indexer un PDF dans PGVector.")
    p_idx.add_argument("--pdf", type=Path, default=None, help="Chemin du PDF à indexer.")
    p_idx.add_argument("--force", action="store_true", help="Forcer la réindexation.")

    sub.add_parser("stats", help="Afficher les statistiques de la base PGVector.")

    p_search = sub.add_parser("search", help="Rechercher dans la base PGVector.")
    p_search.add_argument("--query", "-q", required=True, help="Requête textuelle.")
    p_search.add_argument(
        "--mode",
        choices=["hybride", "texte", "tableau", "image"],
        default="hybride",
    )
    p_search.add_argument("--image", type=Path, default=None, help="Image requête optionnelle.")
    p_search.add_argument("-k", type=int, default=5, help="Nombre de résultats.")

    p_ask = sub.add_parser("ask", help="Poser une question à l'assistant.")
    p_ask.add_argument("--question", "-q", required=True, help="Question utilisateur.")
    p_ask.add_argument("--image", type=Path, default=None, help="Image requête optionnelle.")
    p_ask.add_argument("--mode", choices=["agent", "direct"], default="agent")
    p_ask.add_argument("--model", default=None, help="Nom du modèle Ollama (ex. qwen2.5:1.5b).")

    args = parser.parse_args()

    if args.command == "stats":
        settings = get_settings()
        store = PGVectorMultimodalStore(settings, load_embed_model=False)
        ok, msg = store.health_check()
        print(f"PGVector: {ok} ({msg})")
        print(json.dumps(store.get_stats(), indent=2, ensure_ascii=False))
        docs = store.list_documents()
        for doc in docs:
            print(
                f"- {doc.source_pdf} [{doc.document_id}] | pages={doc.num_pages} | "
                f"textes={doc.num_text_chunks} | tableaux={doc.num_tables} | images={doc.num_images}"
            )
        return

    settings, store, clip_encoder, retriever = _build_runtime(load_embed_model=True)

    if args.command == "index":
        pdf_path = args.pdf or settings.default_pdf_path
        reader = MultimodalPDFReader(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        bundle = reader.parse_pdf(
            pdf_path=pdf_path,
            clip_encoder=clip_encoder,
            extracted_root=settings.extracted_dir,
        )
        info, reindexed = store.index_pdf_bundle(bundle, clip_encoder, force=args.force)
        status = "réindexé" if reindexed else "déjà à jour (idempotent)"
        print(
            f"Document {info.source_pdf} ({info.document_id}) {status} : "
            f"{info.num_pages} pages, {info.num_text_chunks} chunks texte, "
            f"{info.num_tables} tableaux, {info.num_images} images CLIP."
        )
        return

    if args.command == "search":
        if args.mode == "texte":
            items = retriever.search_text(args.query, k=args.k)
        elif args.mode == "tableau":
            items = retriever.search_tables(args.query, k=args.k)
        elif args.mode == "image":
            items = retriever.search_images(args.query, query_image_path=args.image, k=args.k)
        else:
            items = retriever.search_hybrid(args.query, query_image_path=args.image, k=args.k)
        for idx, item in enumerate(items, start=1):
            print(
                f"[{idx}] ({item.modality}) {item.source_pdf} p.{item.page} "
                f"id={item.element_id} score={item.score:.4f}\n{item.content[:280]}\n"
            )
        return

    if args.command == "ask":
        agent = MaintiDocAgent(
            settings=settings,
            retriever=retriever,
            model_override=args.model,
        )
        if args.mode == "agent":
            resp = agent.ask(args.question, image_path=args.image)
        else:
            resp = agent.ask_direct_rag(args.question, image_path=args.image)

        print(f"=== Réponse ({resp.mode} | {resp.model_name} | {resp.latency_s}s) ===")
        print(resp.answer)
        if resp.tool_traces:
            print("\n=== Outils appelés ===")
            for tr in resp.tool_traces:
                print(f"- {tr.name}({tr.args}) [{tr.duration_ms} ms]")
        if resp.images:
            print("\n=== Images associées ===")
            for img in resp.images:
                print(f"- {img['source_pdf']} p.{img['page']} -> {img['image_path']}")


if __name__ == "__main__":
    main()
