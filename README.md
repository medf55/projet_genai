# MaintiDoc — Partie I : RAG Multimodal Agentique

Application modulaire de **RAG multimodal et agentique** réalisée dans le cadre de la **Partie I** du projet intégrateur **MaintiDoc** (*Assistant documentaire multimodal destiné aux techniciens de maintenance*).

Conformément aux consignes de la Partie I, le système ingère un document PDF contenant du **texte**, des **images** et des **tableaux** (`attention is all you need.pdf`, 11 pages, ainsi que tout PDF chargé depuis l'interface) à l'aide de **LlamaIndex**, encode les textes/tableaux/descriptions avec un modèle d'embeddings open source (**`BAAI/bge-m3`**) et les images avec **CLIP** (**`OpenCLIP ViT-B-32`**), stocke les vecteurs et métadonnées dans **PGVector (PostgreSQL)**, et orchestre la recherche et la génération avec un LLM open source (**`Qwen 2.5 1.5B` via Ollama**), **LangChain / LangGraph** et une interface **Streamlit**.

---

## Table des matières

1. [Livrables et structure du dossier](#1-livrables-et-structure-du-dossier)
2. [Installation et exécution](#2-installation-et-exécution)
3. [Démonstration de l'interface Streamlit (captures d'écran)](#3-démonstration-de-linterface-streamlit-captures-décran)
4. [Note technique](#4-note-technique)
   - [4.1 Modèles open source choisis](#41-modèles-open-source-choisis)
   - [4.2 Outils, bibliothèques et schéma PGVector](#42-outils-bibliothèques-et-schéma-pgvector)
   - [4.3 Limites identifiées et perspectives (Parties 2 à 4)](#43-limites-identifiées-et-perspectives-parties-2-à-4)
   - [4.4 Exemples réels de questions / réponses](#44-exemples-réels-de-questions--réponses)

---

## 1. Livrables et structure du dossier

| Livrable demandé (Partie I) | Emplacement | État |
|---|---|---|
| **Code source documenté** (indexation, traitement CLIP, recherche PGVector/RRF, génération et orchestration LangChain/LangGraph, CLI) | [`src/maintidoc_rag/`](./src/maintidoc_rag/) | Livré et testé (`7/7` tests `pytest`) |
| **Base PGVector alimentée** avec les contenus du PDF et leurs métadonnées | [`docker-compose.yml`](./docker-compose.yml), [`docker/Dockerfile.pgvector`](./docker/Dockerfile.pgvector), [`docker/init.sql`](./docker/init.sql) | Opérationnelle (PostgreSQL 15 + `pgvector v0.8.7`) |
| **Interface Streamlit fonctionnelle** avec démonstration sur PDF multimodal (`attention is all you need.pdf`) | [`app.py`](./app.py) + [`docs/screenshots/`](./docs/screenshots/) | Validée (6 captures d'écran réelles) |
| **Note technique** (modèles choisis, outils, limites et exemples de Q/R) | Section [4. Note technique](#4-note-technique) de ce `README.md` | Intégrée |

```text
projet_genai/
├── app.py                              # Interface Streamlit (Assistant RAG, Explorateur PGVector, Architecture)
├── docker-compose.yml                  # Service PostgreSQL + PGVector (et profil optionnel Ollama)
├── docker/
│   ├── Dockerfile.pgvector             # Image PostgreSQL 15 + extension postgresql-15-pgvector
│   └── init.sql                        # CREATE EXTENSION IF NOT EXISTS vector;
├── pyproject.toml                      # Dépendances Python 3.12 et script CLI maintidoc-rag (uv)
├── .env.example                        # Variables d'environnement de référence (sans secrets)
├── src/maintidoc_rag/
│   ├── config.py                       # Configuration Pydantic Settings (PGVector, BGE-M3, CLIP, Ollama)
│   ├── models.py                       # Modèles Pydantic (ExtractedTable, ExtractedImage, AgentResponse, etc.)
│   ├── ingestion.py                    # Lecteur LlamaIndex BaseReader (texte, tableaux Markdown, images PNG)
│   ├── vision.py                       # OpenCLIP ViT-B-32 (512D, L2=1, zero-shot) & descriptions d'images
│   ├── vector_store.py                 # PGVectorStore (LlamaIndex) + table maintidoc_clip_images + registre SQL
│   ├── retriever.py                    # Recherche par modalité et fusion Reciprocal Rank Fusion (RRF)
│   ├── llm.py                          # Couche LLM locale ChatOllama (Qwen 2.5)
│   ├── tools.py                        # 4 outils LangChain @tool
│   ├── agent.py                        # Graphe LangGraph ReAct (MIND <-> BODY) + routage Pydantic ToolDecision
│   └── cli.py                          # CLI maintidoc-rag (index, stats, search, ask)
├── scripts/
│   ├── run_qa_benchmark.py             # Exécution des 5 questions/réponses de référence
│   └── capture_screenshots.py          # Capture Playwright des 6 écrans Streamlit
├── tests/
│   ├── test_ingestion.py               # Extraction multimodale LlamaIndex sur attention is all you need.pdf
│   ├── test_vision_and_retriever.py    # Normalisation CLIP 512D, zero-shot et fusion RRF
│   ├── test_agent_graph.py             # Boucle ReAct déterministe, budget borné et schéma ToolDecision
│   └── test_pgvector_integration.py    # Test d'intégration réel sur PostgreSQL + PGVector
└── docs/
    └── screenshots/                    # 6 captures d'écran réelles de la démo Streamlit
```

---

## 2. Installation et exécution

### 2.1 Prérequis
- **Python 3.12** et **`uv`**
- **Docker Desktop** (pour PostgreSQL + PGVector)
- **Ollama** installé localement (ou via le profil Docker `--profile ollama`)

### 2.2 Configuration et installation Python
```powershell
cd projet_genai
Copy-Item .env.example .env
uv sync --python 3.12
```

### 2.3 Démarrer PGVector (PostgreSQL 15) et Ollama (Qwen 2.5)
```powershell
# Démarrer PostgreSQL + PGVector (port 5432)
docker compose up -d --build

# Vérifier l'extension vector
docker exec maintidoc-pgvector psql -U maintidoc -d maintidoc_rag -c "\dx"

# Télécharger le modèle open source Qwen 2.5 dans Ollama
ollama pull qwen2.5:1.5b
ollama list
```

### 2.4 Indexer le PDF, interroger en CLI, lancer Streamlit et exécuter les tests
```powershell
# 1. Extraire et indexer attention is all you need.pdf dans PGVector
uv run maintidoc-rag index --force

# 2. Vérifier les compteurs dans PostgreSQL / PGVector
uv run maintidoc-rag stats

# 3. Rechercher ou poser une question depuis la CLI
uv run maintidoc-rag search -q "Scaled Dot-Product Attention" --mode hybride -k 5
uv run maintidoc-rag ask -q "Quels sont les scores BLEU du Transformer dans le tableau 2 ?"

# 4. Lancer l'interface Web Streamlit (http://localhost:8501)
uv run streamlit run app.py

# 5. Exécuter toute la suite de tests (unitaires + intégration PGVector)
uv run pytest -v
```

---

## 3. Démonstration de l'interface Streamlit (captures d'écran)

Toutes les captures ci-dessous ont été réalisées en conditions réelles sur `http://127.0.0.1:8501` avec **PostgreSQL + PGVector** (`maintidoc-pgvector`), **`BAAI/bge-m3`**, **`OpenCLIP ViT-B-32`** et **`Ollama (qwen2.5:1.5b)`** sur `attention is all you need.pdf`.

### 3.1 Accueil, état des services (PGVector + Ollama) et ingestion PDF
La barre latérale affiche la connexion active à PGVector (`29` nœuds BGE-M3 + `3` images CLIP), le statut d'**Ollama (`qwen2.5:1.5b`)**, le module d'importation/indexation de PDF et le choix entre **Agent LangChain (ReAct)** et **RAG Direct (RRF)**.

![Accueil Streamlit et statut PGVector + Ollama](./docs/screenshots/01_accueil_sidebar_pgvector.png)

### 3.2 Question textuelle — Architecture encodeur-décodeur du Transformer
L'agent sélectionne `rechercher_texte_pdf` (`2204 ms`), retrouve les passages pertinents et synthétise une réponse en français sourcée (`[attention is all you need.pdf, p. 9]`, latence totale `52.82 s` sur CPU).

![Question textuelle sur l'architecture du Transformer](./docs/screenshots/02_demo_question_texte.png)

### 3.3 Question sur tableau chiffré — Scores BLEU (Tableau 2)
L'agent sélectionne `rechercher_tableaux_pdf` (`597 ms`) puis `rechercher_texte_pdf` (`424 ms`) et affiche les **2 tableaux Markdown retrouvés** ainsi que les traces d'exécution (`90.53 s` sur CPU).

![Question sur le tableau 2 et traces LangChain](./docs/screenshots/03_demo_question_tableau_bleu.png)

### 3.4 Question multimodale — Figures Scaled Dot-Product & Multi-Head Attention
L'agent appelle `rechercher_images_et_schemas` (`1202 ms`, fusion RRF entre vecteurs CLIP 512D et descriptions indexées BGE-M3) et affiche directement les figures extraites (`Figure 2` page 4 avec score RRF `0.0328`, `Figure 1` page 3 avec score RRF `0.0318`) accompagnées de leurs légendes PDF.

![Question multimodale sur les figures d'attention](./docs/screenshots/04_demo_question_multimodale_figures.png)

### 3.5 Abstention contrôlée — Question hors corpus (GPT-4 / MMLU)
L'agent appelle `rechercher_texte_pdf` (`297 ms`) puis `lister_documents_indexes` (`30 ms`), constate l'absence du sujet demandé et s'abstient explicitement en citant uniquement le document présent (`attention is all you need.pdf`, `47.62 s`).

![Abstention vérifiée sur question hors corpus](./docs/screenshots/05_demo_abstention_hors_corpus.png)

### 3.6 Explorateur Multimodal & Base PGVector
L'onglet Explorateur affiche les indicateurs issus de PostgreSQL (`1` document, `23` chunks texte BGE-M3, `3` tableaux Markdown, `3` vecteurs CLIP 512D, `3` descriptions d'images), le registre `maintidoc_documents` et la galerie visuelle des figures extraites.

![Explorateur Multimodal et base PGVector](./docs/screenshots/06_explorateur_pgvector_multimodal.png)

---

## 4. Note technique

### 4.1 Modèles open source choisis

| Composant | Modèle choisi | Dimensions / Caractéristiques | Justification |
|---|---|---|---|
| **Embeddings textuels** | **`BAAI/bge-m3`** (open source, MIT) | 1024D, normalisé $L_2$, contexte 8192 tokens | Modèle multilingue FR/EN recommandé dans la feuille de route MaintiDoc. Essentiel pour interroger en **français** un PDF technique rédigé en **anglais** (*cross-lingual retrieval*) sur les textes, tableaux Markdown et descriptions d'images. |
| **Embeddings visuels & tagging** | **`OpenCLIP ViT-B-32`** (`laion2b_s34b_b79k`, open source) | 512D, normalisé $L_2$ | Encode textes et images dans le même espace latent (recherche texte→image et image→image). Permet également une classification *zero-shot* rapide des figures extraites (ex. *Schéma du mécanisme d'attention* à **99,9 %–100 %** sur la Figure 2 ; *Architecture Transformer* à **77,4 %** sur la Figure 1). |
| **LLM local (génération & agent)** | **`Qwen 2.5 1.5B Instruct`** (`qwen2.5:1.5b` via **Ollama**, Apache 2.0) | Quantifié Q4_K_M (~986 Mo) | Modèle open source léger exécutable localement sur CPU sans GPU dédié (16 Go RAM), configuré avec `num_ctx=2560`, `num_predict=240` et `repeat_penalty=1.18`. Le modèle plus grand `qwen2.5:3b` ou `7b` reste sélectionnable dans l'interface ou `.env` sur machine équipée d'un GPU. |

### 4.2 Outils, bibliothèques et schéma PGVector

#### Pile technique
- **LlamaIndex** (`llama-index-core`, `llama-index-embeddings-huggingface`, `llama-index-vector-stores-postgres`) :
  - `MultimodalPDFReader` hérite de `BaseReader` ; chaque page PDF est convertie en `Document` LlamaIndex avec identifiant unique par page (`{doc_id}:page_{p}`) et relation `NodeRelationship.SOURCE` vers `doc_id`.
  - Découpage textuel via `SentenceSplitter` (`chunk_size=512`, `chunk_overlap=64`, tokenizer regex évitant les restrictions `nltk.pathsec` sous Windows).
- **PyMuPDF (`pymupdf`) & `pdfplumber`** :
  - Extraction du texte par page, des tableaux structurés convertis en Markdown (`page.find_tables()` avec repli `pdfplumber`) et des images embarquées dédupliquées par `xref` et SHA-256 (filtrage `< 60×60 px`).
- **PostgreSQL 15 + `pgvector v0.8.7`** (Docker Compose) :
  - `maintidoc_documents` : registre relationnel des PDF indexés (idempotence par SHA-256).
  - `data_maintidoc_text_nodes` : table gérée par LlamaIndex `PGVectorStore` stockant les embeddings `BAAI/bge-m3` (`vector(1024)`).
  - `maintidoc_clip_images` : table dédiée stockant les embeddings visuels `OpenCLIP ViT-B-32` (`vector(512)`), les chemins PNG, les légendes PDF, les tags CLIP JSONB et les descriptions indexables.

**Volumes réellement vérifiés dans PGVector sur `attention is all you need.pdf` (`11` pages) :**
- `maintidoc_documents` : **1** document (`attention_is_all_you_need_d87d482d`)
- `data_maintidoc_text_nodes` : **29** nœuds répartis sur les 11 pages (**23** `texte`, **3** `tableau` pages 6/8/9, **3** `image_description` pages 3/4)
- `maintidoc_clip_images` : **3** figures (`fig_p3_1` page 3, `fig_p4_1` et `fig_p4_2` page 4)

#### Compensation du *CLIP Modality Gap* (Fusion RRF)
Dans `MultimodalRetriever` ([`retriever.py`](./src/maintidoc_rag/retriever.py)), la recherche d'images fusionne via **Reciprocal Rank Fusion** ($\text{score}(d) = \sum_i \frac{1}{60 + \text{rang}_i(d)}$) les résultats visuels **CLIP (512D)** et les résultats sémantiques **BGE-M3 (1024D)** sur les descriptions textuelles des images.

#### Orchestration agentique LangChain & LangGraph
Le graphe ReAct (`START -> mind <-> body -> END` dans [`agent.py`](./src/maintidoc_rag/agent.py)) expose **4 outils `@tool`** ([`tools.py`](./src/maintidoc_rag/tools.py)) avec un budget borné à `max_tool_calls=4` :
1. `rechercher_texte_pdf(requete, k)` — passages textuels BGE-M3.
2. `rechercher_tableaux_pdf(requete, k)` — tableaux Markdown BGE-M3.
3. `rechercher_images_et_schemas(requete, chemin_image, k)` — figures/schémas via RRF (CLIP + descriptions).
4. `lister_documents_indexes()` — inventaire des documents enregistrés dans `maintidoc_documents`.

**Adaptation technique pour `qwen2.5:1.5b` :** les tests ont montré que `qwen2.5:1.5b` n'émet pas de `tool_calls` fiables via `bind_tools()` natif sur Ollama (`tool_calls: []`). Le nœud `mind` utilise donc `llm.with_structured_output(ToolDecision)` (schéma Pydantic contraint en JSON Schema natif d'Ollama) pour sélectionner l'outil et sa requête, génère un `AIMessage(tool_calls=...)` exécuté par `ToolNode` dans `body`, puis synthétise la réponse finale à partir des observations PGVector. Les extraits d'outils sont explicitement traités comme des données non fiables (*défense anti-injection de prompt*).

### 4.3 Limites identifiées et perspectives (Parties 2 à 4)

1. **Artefacts d'extraction PDF sur les tableaux sans filets verticaux :** sur `attention is all you need.pdf`, `PyMuPDF` extrait les Tableaux 1, 2 et 3 (pages 6, 8 et 9), mais sépare certains points décimaux des cellules du Tableau 2 (ex. `273 .` / `381 .` au lieu de `27.3` / `38.1`), ce qui se répercute directement dans la réponse générée sur Q2. Par ailleurs, le Tableau 4 (page 10, sans bordures) reste capturé dans le flux textuel. Un parseur de mise en page dédié (type Docling / Table Transformer) corrigerait ce point.
2. **Qualité de raisonnement et latence sur CPU d'un LLM 1.5B :** sur un poste sans GPU (Intel i7-1185G7, 16 Go RAM), l'exécution de `qwen2.5:1.5b` prend ~`41 s` à `132 s` par requête (hors mise en veille) et nécessite un routage structuré Pydantic (`ToolDecision`) ainsi qu'une synthèse concise (`num_predict=240`). Ce petit modèle peut occasionnellement simplifier ou confondre certains termes techniques (ex. Q1 ou Q4 où il choisit `rechercher_texte_pdf` plutôt que `rechercher_tableaux_pdf`). Un modèle `qwen2.5:7b` ou `Qwen2.5-VL-7B-Instruct` sur GPU (24 Go) résoudrait ces deux limites.
3. **Descriptions d'images sans VLM local :** faute de GPU pour exécuter un modèle vision-langage lourd (`Qwen2.5-VL-7B-Instruct`) en local, les descriptions indexées s'appuient sur la légende PDF, le contexte textuel de la page et les tags *zero-shot* CLIP. Des schémas ou photographies sans légende nécessiteront l'intégration VLM prévue en **Partie 2**.
4. **Périmètre volontairement limité à la Partie I :** le fine-tuning d'un reranker multilingue (`nDCG@5`, `MRR@10`) relève de la **Partie 2** ; l'intégration du serveur MCP (`get_equipment_history`, `create_ticket`) et l'interruption pour validation humaine relèvent de la **Partie 3** ; l'authentification/RBAC et les bots Telegram/Discord relèvent de la **Partie 4**.

### 4.4 Exemples réels de questions / réponses

Les 5 exemples ci-dessous proviennent directement de l'exécution réelle avec **`ollama:qwen2.5:1.5b`** sur la base PGVector (`scripts/run_qa_benchmark.py` / [`data/qa_benchmark_results.json`](./data/qa_benchmark_results.json) et captures Streamlit).

| Scénario | Outil(s) déclenché(s) | Latence observée | Comportement observé |
|---|---|---|---|
| **Q1 — Texte (Architecture)** | `rechercher_texte_pdf` | `52,82 s` (Streamlit) | Retrouve les passages textuels, résume l'encodeur/décodeur et cite `[attention is all you need.pdf, p. 9]`. |
| **Q2 — Tableau chiffré (Table 2)** | `rechercher_tableaux_pdf`, `rechercher_texte_pdf` | `90,53 s` (Streamlit) | Retrouve `table_p8_1` et `text_p8_1` ; restitue `273` / `381` (reflet fidèle de l'artefact `273 .` / `381 .` extrait du PDF par PyMuPDF). |
| **Q3 — Multimodal (Figures)** | `rechercher_images_et_schemas` | `77,38 s` (Streamlit) / `132,08 s` (CLI) | Retrouve `Figure 2` (p. 4, RRF `0,0328`) et `Figure 1` (p. 3, RRF `0,0318`) avec affichage des images dans Streamlit. |
| **Q4 — Complexité (Table 1)** | `rechercher_texte_pdf` | `82,61 s` (CLI) | Retrouve les passages de la p. 6–7 et extrait `O(n/r)`, `O(n · d2)`, `O(k · n · d2)` avec citations p. 6 et p. 7. |
| **Q5 — Abstention (Hors corpus)** | `rechercher_texte_pdf`, `lister_documents_indexes` | `47,62 s` (Streamlit) / `40,99 s` (CLI) | Vérifie le corpus et répond explicitement que **GPT-4** et **MMLU** sont absents de `attention is all you need.pdf`. |

#### Détail des réponses générées (`ollama:qwen2.5:1.5b`)

- **Q1 :** *« Comment fonctionne l'architecture encodeur-décodeur du Transformer selon l'article ? »*
  > L'architecture du Transformer est décrite dans l'article `[attention is all you need.pdf, p. 9]`. Elle comprend un encodage et une décodure séparés par des couches de neurones à attention (*encoder-decoder*). Le modèle utilise une architecture modulaire avec plusieurs sous-étages pour chaque étape d'encodage ou de décodage. Chaque étape est composée de deux sous-steps, un réseau de neurones et une opération de normalisation des couches.

- **Q2 :** *« Quels sont les scores BLEU obtenus par le Transformer (base et big) sur WMT 2014 English-to-German et English-to-French dans le tableau 2 ? »*
  > Les scores BLEU obtenus par le Transformer (base et big) sur WMT 2014 English-to-German et English-to-French dans le tableau 2 sont respectivement : **273** pour la version base et **381** pour la version grand. *(Illustre directement l'artefact d'extraction `273 .` / `381 .` dans `table_p8_1` mentionné dans les limites.)*

- **Q3 :** *« Décris les figures qui illustrent le mécanisme Scaled Dot-Product Attention et le Multi-Head Attention dans le document. »*
  > Les figures qui illustrent le mécanisme Scaled Dot-Product Attention et Multi-Head Attention dans le document sont présentées à des pages 4 et 3 respectivement.
  > - **Figure 2 de la page 4** montre un schéma du mécanisme d'attention (*Scaled Dot-Product / Multi-Head*). Elle illustre que les clés utilisent toutes les entrées, divisées par $\sqrt{d_k}$ pour obtenir une attention plus équilibrée. En pratique, l'algorithme calcule la fonction sur plusieurs requêtes simultanément.
  > - **Figure 1 de la page 3** représente le modèle d'architecture du Transformer avec un schéma technique ou diagramme de flux (77 %) et un schéma du mécanisme d'attention (23 %).

- **Q4 :** *« Quelle est la complexité par couche de la self-attention comparée aux couches récurrentes et convolutives dans le tableau 1 ? »*
  > La complexité par couche de la self-attention est comparée à celle des couches récurrentes et convolutives dans le tableau 1 :
  > - **Self-Attention (restricted)** : `O(n/r)` (Source : `attention is all you need.pdf, p. 6`)
  > - **Recurrent** : `O(n · d2)` (Source : `attention is all you need.pdf, p. 7`)
  > - **Convolutional** : `O(k · n · d2)` (Source : `attention is all you need.pdf, p. 7`)

- **Q5 :** *« Quels sont les résultats de GPT-4 sur le benchmark MMLU mentionnés dans ce document ? »*
  > Attention ! Le sujet principal demandé est absent du corpus indexé (`attention is all you need.pdf`). Il n'y a aucune mention de GPT-4 ou MMLU dans ce document. Pourriez-vous préciser le modèle et la benchmark que vous cherchez à connaître ?
