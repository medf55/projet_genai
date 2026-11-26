"""Interface utilisateur Streamlit pour MaintiDoc — Partie I : RAG Multimodal Agentique."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from maintidoc_rag.agent import MaintiDocAgent
from maintidoc_rag.config import Settings, get_settings
from maintidoc_rag.ingestion import MultimodalPDFReader
from maintidoc_rag.llm import check_ollama_status
from maintidoc_rag.models import AgentResponse
from maintidoc_rag.retriever import MultimodalRetriever
from maintidoc_rag.vector_store import PGVectorMultimodalStore
from maintidoc_rag.vision import CLIPVisualEncoder

st.set_page_config(
    page_title="MaintiDoc — Partie I | RAG Multimodal Agentique",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc;
    padding: 1.15rem 1.4rem;
    border-radius: 12px;
    margin-bottom: 1rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hero-banner h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.55rem;
    font-weight: 700;
}
.hero-banner p {
    margin: 0;
    font-size: 0.92rem;
    color: #cbd5e1;
}
.kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    text-align: center;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0f172a;
}
.kpi-label {
    font-size: 0.8rem;
    color: #475569;
    margin-top: 0.15rem;
}
.badge {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.badge-texte { background: #dbeafe; color: #1e40af; }
.badge-tableau { background: #dcfce7; color: #166534; }
.badge-image { background: #fef3c7; color: #92400e; }
.badge-tool { background: #ede9fe; color: #5b21b6; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEMO_QUESTIONS: list[tuple[str, str]] = [
    (
        "📄 Architecture Transformer",
        "Comment fonctionne l'architecture encodeur-décodeur du Transformer selon l'article ?",
    ),
    (
        "📊 Scores BLEU (Tableau 2)",
        "Quels sont les scores BLEU obtenus par le Transformer (base et big) sur WMT 2014 English-to-German et English-to-French dans le tableau 2 ?",
    ),
    (
        "🖼️ Figures Attention (Multimodal)",
        "Décris les figures qui illustrent le mécanisme Scaled Dot-Product Attention et le Multi-Head Attention dans le document.",
    ),
    (
        "⚡ Complexité (Tableau 1)",
        "Quelle est la complexité par couche de la self-attention comparée aux couches récurrentes et convolutives dans le tableau 1 ?",
    ),
    (
        "🛡️ Hors corpus (Abstention)",
        "Quels sont les résultats de GPT-4 sur le benchmark MMLU mentionnés dans ce document ?",
    ),
]


@st.cache_resource(show_spinner="Chargement de PGVector, BGE-M3 et OpenCLIP ViT-B-32...")
def get_runtime() -> tuple[Settings, PGVectorMultimodalStore, CLIPVisualEncoder, MultimodalRetriever]:
    """Initialise une seule fois les composants lourds (embeddings + connexion PGVector)."""
    settings = get_settings()
    store = PGVectorMultimodalStore(settings, load_embed_model=True)
    clip_encoder = CLIPVisualEncoder(
        model_name=settings.clip_model_name,
        pretrained=settings.clip_pretrained,
    )
    retriever = MultimodalRetriever(store=store, clip_encoder=clip_encoder)
    return settings, store, clip_encoder, retriever


def _save_uploaded_file(uploaded_file: Any, target_dir: Path) -> Path:
    """Enregistre un fichier téléversé Streamlit sur disque."""
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _render_badge(modality: str) -> str:
    """Retourne un badge HTML coloré selon la modalité."""
    if modality == "tableau":
        cls = "badge-tableau"
        label = "TABLEAU"
    elif modality in ("image_clip", "image_description"):
        cls = "badge-image"
        label = "IMAGE / CLIP"
    else:
        cls = "badge-texte"
        label = "TEXTE"
    return f'<span class="badge {cls}">{label}</span>'


def _render_response_details(resp: AgentResponse) -> None:
    """Affiche les traces agentiques, figures et sources d'une réponse."""
    st.caption(
        f"Mode : **{resp.mode.upper()}** · Modèle : `{resp.model_name}` · "
        f"Latence : **{resp.latency_s:.2f} s** · Sources : **{len(resp.sources)}**"
    )

    if resp.tool_traces:
        with st.expander(f"🤖 Trace agentique LangChain ({len(resp.tool_traces)} appel(s) d'outil)", expanded=True):
            for idx, tr in enumerate(resp.tool_traces, start=1):
                st.markdown(
                    f'<span class="badge badge-tool">Outil {idx}</span> '
                    f'<code>{tr.name}</code> · <code>{tr.args}</code> · '
                    f'<em>{tr.duration_ms:.0f} ms</em>',
                    unsafe_allow_html=True,
                )

    if resp.images:
        st.markdown("#### 🖼️ Figures et schémas retrouvés")
        cols = st.columns(min(len(resp.images), 3))
        for idx, img in enumerate(resp.images[:3]):
            with cols[idx]:
                img_path = Path(str(img.get("image_path", "")))
                if img_path.is_file():
                    st.image(
                        str(img_path),
                        caption=f"{img.get('source_pdf', '')} — Page {img.get('page', '?')} (score RRF: {img.get('score', 0):.4f})",
                        use_container_width=True,
                    )
                if img.get("caption_pdf"):
                    st.caption(f"**Légende PDF :** {img['caption_pdf']}")
                tags = img.get("clip_tags") or []
                if tags:
                    tags_str = " · ".join(f"{t[0]} ({t[1]:.0%})" for t in tags[:2])
                    st.caption(f"**CLIP zero-shot :** {tags_str}")

    if resp.tables:
        with st.expander(f"📊 Tableaux Markdown retrouvés ({len(resp.tables)})", expanded=False):
            for tab in resp.tables:
                st.markdown(f"**{tab['source_pdf']} — Page {tab['page']}** (`{tab['element_id']}`)")
                st.markdown(tab["markdown"])
                st.divider()

    if resp.sources:
        with st.expander(f"📚 Sources PGVector consultées ({len(resp.sources)})", expanded=False):
            for src in resp.sources:
                st.markdown(
                    f"{_render_badge(src.modality)} **{src.source_pdf}** — Page {src.page} "
                    f"(`{src.element_id}`, score=`{src.score:.4f}`)",
                    unsafe_allow_html=True,
                )
                st.text(src.content[:500])


def main() -> None:
    """Point d'entrée de l'interface Streamlit MaintiDoc Partie I."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🔧 MaintiDoc — Partie I : RAG Multimodal Agentique</h1>
            <p>Ingestion PDF LlamaIndex (Texte, Tableaux, Images) · Embeddings BGE-M3 & OpenCLIP ViT-B-32 · PGVector · Orchestration LangChain/LangGraph & Qwen 2.5 (Ollama)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        settings, store, clip_encoder, retriever = get_runtime()
        pg_ok, pg_msg = store.health_check()
    except Exception as exc:
        st.error(
            f"Impossible d'initialiser PGVector ou les modèles d'embeddings : {exc}\n\n"
            "Vérifiez que PostgreSQL + PGVector est démarré (`docker compose up -d`)."
        )
        st.stop()

    ollama_ok, ollama_models, ollama_err = check_ollama_status(settings.ollama_base_url)
    stats = store.get_stats() if pg_ok else {}
    docs = store.list_documents() if pg_ok else []

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("⚙️ État & Paramètres")

        if pg_ok:
            st.success(
                f"PGVector connecté · {stats.get('total_text_nodes', 0)} nœuds texte/tableaux/desc · "
                f"{stats.get('clip_images', 0)} images CLIP"
            )
        else:
            st.error(f"PGVector hors ligne : {pg_msg}")

        if ollama_ok and ollama_models:
            models_txt = ", ".join(ollama_models)
            st.success(f"Ollama actif · `{models_txt}`")
        elif ollama_ok:
            st.warning(f"Ollama actif mais aucun modèle tiré (`ollama pull {settings.ollama_model}`).")
        else:
            st.error(f"Ollama indisponible ({ollama_err})")

        st.info(
            f"Embeddings : `{settings.text_embedding_model}` (1024D) & "
            f"`CLIP {settings.clip_model_name}` (512D)"
        )

        st.divider()
        st.subheader("📥 Indexation PDF (LlamaIndex)")
        force_reindex = st.checkbox("Forcer la réindexation", value=False)
        uploaded_pdf = st.file_uploader("Charger un fichier PDF", type=["pdf"])

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            index_uploaded = st.button("Indexer PDF", use_container_width=True, disabled=uploaded_pdf is None)
        with col_btn2:
            index_default = st.button("Indexer Attention PDF", use_container_width=True)

        if index_uploaded and uploaded_pdf is not None:
            saved_pdf = _save_uploaded_file(uploaded_pdf, settings.uploads_dir)
            with st.spinner(f"Extraction LlamaIndex & indexation PGVector de {saved_pdf.name}..."):
                reader = MultimodalPDFReader(settings.chunk_size, settings.chunk_overlap)
                bundle = reader.parse_pdf(saved_pdf, clip_encoder=clip_encoder, extracted_root=settings.extracted_dir)
                info, reindexed = store.index_pdf_bundle(bundle, clip_encoder, force=force_reindex)
            st.success(
                f"{info.source_pdf} {'indexé' if reindexed else 'déjà présent'} "
                f"({info.num_text_chunks} textes, {info.num_tables} tableaux, {info.num_images} images)."
            )
            st.rerun()

        if index_default:
            if not settings.default_pdf_path.is_file():
                st.error(f"Fichier introuvable : {settings.default_pdf_path}")
            else:
                with st.spinner("Extraction LlamaIndex & indexation PGVector en cours..."):
                    reader = MultimodalPDFReader(settings.chunk_size, settings.chunk_overlap)
                    bundle = reader.parse_pdf(
                        settings.default_pdf_path,
                        clip_encoder=clip_encoder,
                        extracted_root=settings.extracted_dir,
                    )
                    info, reindexed = store.index_pdf_bundle(bundle, clip_encoder, force=force_reindex)
                st.success(
                    f"{info.source_pdf} {'indexé' if reindexed else 'déjà présent'} "
                    f"({info.num_text_chunks} textes, {info.num_tables} tableaux, {info.num_images} images)."
                )
                st.rerun()

        st.divider()
        st.subheader("🎛️ Orchestration & Modèle")
        doc_options: dict[str, str | None] = {"Tous les documents": None}
        for d in docs:
            doc_options[f"{d.source_pdf} ({d.num_pages} p.)"] = d.document_id
        selected_doc_label = st.selectbox("Corpus cible", list(doc_options.keys()))
        selected_doc_id = doc_options[selected_doc_label]

        mode_label = st.radio(
            "Pipeline",
            ["Agent LangChain (ReAct)", "RAG Direct (RRF)"],
            index=0,
        )
        default_model = (
            ollama_models[0]
            if ollama_models and settings.ollama_model not in ollama_models
            else settings.ollama_model
        )
        model_choice = st.text_input("Modèle Ollama (open source)", value=default_model)
        top_k = st.slider("Top-K (RAG Direct)", min_value=3, max_value=10, value=6)

        st.divider()
        st.subheader("💡 Questions de démonstration")
        for btn_label, q_text in DEMO_QUESTIONS:
            if st.button(btn_label, use_container_width=True):
                st.session_state.pending_question = q_text

        if st.button("🗑️ Effacer la conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ---------------- ONGLETS PRINCIPAUX ----------------
    tab_chat, tab_explorer, tab_arch = st.tabs(
        [
            "💬 Assistant RAG Agentique",
            "🗄️ Explorateur Multimodal & PGVector",
            "🏗️ Architecture & Outils",
        ]
    )

    with tab_chat:
        if not docs:
            st.warning(
                "Aucun document n'est encore indexé dans PGVector. "
                "Cliquez sur **Indexer Attention PDF** dans la barre latérale ou chargez un PDF."
            )

        query_image_path: Path | None = None
        with st.expander("🔍 Joindre une image requête (recherche visuelle CLIP image→image)", expanded=False):
            uploaded_q_img = st.file_uploader(
                "Image / schéma / photo à rechercher dans le PDF",
                type=["png", "jpg", "jpeg", "webp"],
                key="query_image_uploader",
            )
            if uploaded_q_img is not None:
                query_image_path = _save_uploaded_file(uploaded_q_img, settings.uploads_dir)
                st.image(str(query_image_path), caption="Image requête jointe", width=260)

        for entry in st.session_state.messages:
            with st.chat_message(entry["role"]):
                st.markdown(entry["content"])
                if entry.get("response") is not None:
                    _render_response_details(entry["response"])

        chat_prompt = st.chat_input("Posez votre question technique sur le document PDF...")
        question_to_run = chat_prompt or st.session_state.pending_question
        if st.session_state.pending_question:
            st.session_state.pending_question = None

        if question_to_run:
            st.session_state.messages.append({"role": "user", "content": question_to_run})
            with st.chat_message("user"):
                st.markdown(question_to_run)

            with st.chat_message("assistant"):
                with st.spinner(f"Exécution en cours ({mode_label} · ollama:{model_choice})..."):
                    try:
                        agent = MaintiDocAgent(
                            settings=settings,
                            retriever=retriever,
                            model_override=model_choice,
                            document_id=selected_doc_id,
                        )
                        if mode_label.startswith("Agent"):
                            resp = agent.ask(question_to_run, image_path=query_image_path)
                        else:
                            resp = agent.ask_direct_rag(
                                question_to_run,
                                image_path=query_image_path,
                                k=top_k,
                                document_id=selected_doc_id,
                            )
                        st.markdown(resp.answer)
                        _render_response_details(resp)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": resp.answer, "response": resp}
                        )
                    except Exception as exc:
                        err_msg = f"Erreur lors de l'exécution Ollama/RAG : {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg}
                        )

    with tab_explorer:
        st.subheader("📊 État de la base PostgreSQL / PGVector")
        k1, k2, k3, k4, k5 = st.columns(5)
        kpis = [
            (k1, stats.get("documents", 0), "Documents PDF"),
            (k2, stats.get("texte", 0), "Chunks Texte (BGE-M3)"),
            (k3, stats.get("tableau", 0), "Tableaux Markdown"),
            (k4, stats.get("clip_images", 0), "Vecteurs CLIP (512D)"),
            (k5, stats.get("image_description", 0), "Descriptions Images"),
        ]
        for col, val, label in kpis:
            with col:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-value">{val}</div>'
                    f'<div class="kpi-label">{label}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("### 📄 Documents enregistrés dans `maintidoc_documents`")
        if docs:
            st.dataframe(
                [
                    {
                        "document_id": d.document_id,
                        "source_pdf": d.source_pdf,
                        "pages": d.num_pages,
                        "chunks_texte": d.num_text_chunks,
                        "tableaux": d.num_tables,
                        "images_clip": d.num_images,
                        "sha256": d.pdf_sha256[:12] + "...",
                    }
                    for d in docs
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Aucun document enregistré.")

        sub_img, sub_tab, sub_txt = st.tabs(
            ["🖼️ Images & Tags CLIP", "📊 Tableaux Markdown", "📝 Chunks Texte LlamaIndex"]
        )

        with sub_img:
            imgs = store.list_images(document_id=selected_doc_id)
            if not imgs:
                st.info("Aucune image indexée.")
            else:
                cols = st.columns(min(len(imgs), 3))
                for idx, im in enumerate(imgs):
                    with cols[idx % 3]:
                        p = Path(im["image_path"])
                        if p.is_file():
                            st.image(str(p), use_container_width=True)
                        st.markdown(f"**{im['source_pdf']} — Page {im['page']}** (`{im['element_id']}`)")
                        st.caption(f"Résolution : {im['width']}×{im['height']} px")
                        if im.get("caption_pdf"):
                            st.caption(f"**Légende :** {im['caption_pdf']}")
                        st.text(im["description"])

        with sub_tab:
            tbls = store.list_tables(document_id=selected_doc_id)
            if not tbls:
                st.info("Aucun tableau extrait.")
            else:
                for tb in tbls:
                    meta = tb.get("metadata_") or {}
                    st.markdown(
                        f"**{meta.get('source_pdf', '')} — Page {meta.get('page', '?')}** "
                        f"(`{meta.get('element_id', '')}`)"
                    )
                    st.markdown(tb["text"])
                    st.divider()

        with sub_txt:
            samples = store.list_text_samples(document_id=selected_doc_id, limit=25)
            if not samples:
                st.info("Aucun passage textuel indexé.")
            else:
                for sm in samples:
                    meta = sm.get("metadata_") or {}
                    with st.expander(
                        f"{meta.get('source_pdf', '')} — Page {meta.get('page', '?')} · `{meta.get('element_id', '')}`"
                    ):
                        st.write(sm["text"])

    with tab_arch:
        st.subheader("🏗️ Architecture MaintiDoc — Partie I")
        st.markdown(
            """
            1. **Extraction & Découpage (LlamaIndex)** : `MultimodalPDFReader` (héritant de `BaseReader`) extrait le texte page par page (`SentenceSplitter`), les tableaux (`PyMuPDF` + repli `pdfplumber` en Markdown) et les figures embarquées (`PNG` dédupliquées par SHA-256).
            2. **Encodage Multimodal** :
               - Texte, tableaux et descriptions d'images : **`BAAI/bge-m3`** (1024 dimensions, multilingue FR/EN).
               - Images & recherche visuelle : **`OpenCLIP ViT-B-32`** (`laion2b_s34b_b79k`, 512 dimensions, normalisation $L_2$) + classement *zero-shot* et génération de descriptions indexables.
            3. **Stockage Vectoriel PGVector** : PostgreSQL 15 + `pgvector` via `PGVectorStore` de LlamaIndex (`data_maintidoc_text_nodes`) et table vectorielle dédiée aux images CLIP (`maintidoc_clip_images`).
            4. **Orchestration Agentique LangChain / LangGraph** : boucle ReAct `MIND <-> BODY` bornée (`max_tool_calls=4`) sélectionnant dynamiquement parmi 4 outils (`rechercher_texte_pdf`, `rechercher_tableaux_pdf`, `rechercher_images_et_schemas`, `lister_documents_indexes`) et pilotant **Qwen 2.5** localement via **Ollama**.
            """
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 🛠️ Outils LangChain exposés")
            st.markdown(
                """
                - `rechercher_texte_pdf(requete, k)` : passages textuels BGE-M3
                - `rechercher_tableaux_pdf(requete, k)` : tableaux Markdown BGE-M3
                - `rechercher_images_et_schemas(requete, chemin_image, k)` : fusion RRF (CLIP + descriptions)
                - `lister_documents_indexes()` : inventaire du corpus PGVector
                """
            )
        with col_b:
            st.markdown("#### ⚙️ Configuration active")
            st.json(
                {
                    "postgres": f"{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}",
                    "text_embedding": f"{settings.text_embedding_model} ({settings.text_embedding_dim}D)",
                    "clip_model": f"{settings.clip_model_name} / {settings.clip_pretrained} ({settings.clip_embedding_dim}D)",
                    "llm": f"ollama:{model_choice}",
                    "max_tool_calls": settings.max_tool_calls,
                }
            )


if __name__ == "__main__":
    main()
