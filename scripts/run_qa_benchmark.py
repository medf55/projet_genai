"""Exécute 5 requêtes réelles sur MaintiDoc Partie I (PGVector + LangChain + Ollama Qwen 2.5)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from maintidoc_rag.agent import MaintiDocAgent
from maintidoc_rag.config import PROJECT_ROOT, get_settings
from maintidoc_rag.llm import check_ollama_status
from maintidoc_rag.retriever import MultimodalRetriever
from maintidoc_rag.vector_store import PGVectorMultimodalStore
from maintidoc_rag.vision import CLIPVisualEncoder

QUESTIONS = [
    {
        "id": "Q1_texte",
        "category": "Texte (Architecture)",
        "question": "Comment fonctionne l'architecture encodeur-décodeur du Transformer selon l'article ?",
    },
    {
        "id": "Q2_tableau",
        "category": "Tableau chiffré (Table 2)",
        "question": "Quels sont les scores BLEU obtenus par le Transformer (base et big) sur WMT 2014 English-to-German et English-to-French dans le tableau 2 ?",
    },
    {
        "id": "Q3_multimodal",
        "category": "Multimodal (Figures / CLIP)",
        "question": "Décris les figures qui illustrent le mécanisme Scaled Dot-Product Attention et le Multi-Head Attention dans le document.",
    },
    {
        "id": "Q4_hybride",
        "category": "Hybride Texte + Tableau (Table 1)",
        "question": "Quelle est la complexité par couche de la self-attention comparée aux couches récurrentes et convolutives dans le tableau 1 ?",
    },
    {
        "id": "Q5_abstention",
        "category": "Hors corpus (Abstention)",
        "question": "Quels sont les résultats de GPT-4 sur le benchmark MMLU mentionnés dans ce document ?",
    },
]


def main() -> None:
    settings = get_settings()
    ok, models, err = check_ollama_status(settings.ollama_base_url)
    if not ok or not models:
        raise RuntimeError(f"Ollama indisponible ou sans modèle : {err} (modèles={models})")

    print(f"Ollama opérationnel | Modèle configuré : {settings.ollama_model} | Disponibles : {models}")
    store = PGVectorMultimodalStore(settings, load_embed_model=True)
    clip_encoder = CLIPVisualEncoder(settings.clip_model_name, settings.clip_pretrained)
    retriever = MultimodalRetriever(store=store, clip_encoder=clip_encoder)
    agent = MaintiDocAgent(settings=settings, retriever=retriever)

    results = []
    for item in QUESTIONS:
        print(f"\n>>> [{item['id']}] {item['question']}", flush=True)
        resp = agent.ask(item["question"])
        print(f"Latence: {resp.latency_s}s | Outils: {[t.name for t in resp.tool_traces]}", flush=True)
        print(resp.answer[:500], flush=True)
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "model_name": resp.model_name,
                "latency_s": resp.latency_s,
                "tool_traces": [t.model_dump() for t in resp.tool_traces],
                "images": resp.images,
                "tables_count": len(resp.tables),
                "sources_summary": [
                    {
                        "modality": s.modality,
                        "source_pdf": s.source_pdf,
                        "page": s.page,
                        "element_id": s.element_id,
                        "score": s.score,
                    }
                    for s in resp.sources
                ],
                "answer": resp.answer,
            }
        )

    out_file = PROJECT_ROOT / "data" / "qa_benchmark_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats enregistrés dans {out_file}")


if __name__ == "__main__":
    main()
