"""Encodage visuel multimodal CLIP et génération de descriptions d'images."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import open_clip
import torch
from PIL import Image

CLIP_ZERO_SHOT_LABELS: list[tuple[str, str]] = [
    (
        "a neural network transformer architecture block diagram with encoder and decoder",
        "Architecture Transformer (encodeur / décodeur)",
    ),
    (
        "a diagram of attention mechanism with MatMul, Softmax, Scale, and Mask blocks",
        "Schéma du mécanisme d'attention (Scaled Dot-Product / Multi-Head)",
    ),
    (
        "a technical chart, plot, or performance curve with axes",
        "Graphique ou courbe de résultats",
    ),
    (
        "a structured comparison table with numbers and columns",
        "Tableau comparatif chiffré",
    ),
    (
        "an industrial control panel with indicator lights, switches, or gauges",
        "Panneau de commande ou voyants industriels",
    ),
    (
        "a mechanical or electrical engineering schematic diagram",
        "Schéma technique ou diagramme de flux",
    ),
    (
        "a photograph of industrial machinery, pump, motor, or equipment",
        "Photographie d'équipement ou composant",
    ),
    (
        "mathematical equations, formulas, and scientific notation",
        "Formules et notation mathématique",
    ),
]


class CLIPVisualEncoder:
    """Encodeur multimodal OpenCLIP produisant des vecteurs L2-normalisés (512D)."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
        )
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._embedding_dim = int(self.model.text_projection.shape[1])
        self._cached_label_vectors: torch.Tensor | None = None

    @property
    def embedding_dim(self) -> int:
        """Dimension de l'espace latent CLIP."""
        return self._embedding_dim

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode et normalise L2 une liste de textes."""
        if not texts:
            return []
        tokens = self.tokenizer(texts).to(self.device)
        vectors = self.model.encode_text(tokens).float()
        vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return vectors.cpu().tolist()

    def encode_text(self, text: str) -> list[float]:
        """Encode et normalise L2 un texte unique."""
        return self.encode_texts([text])[0]

    @torch.inference_mode()
    def encode_images(self, image_paths: list[str | Path]) -> list[list[float]]:
        """Encode et normalise L2 un lot d'images locales."""
        if not image_paths:
            return []
        tensors = []
        for image_path in image_paths:
            path = Path(image_path)
            if not path.is_file():
                raise FileNotFoundError(f"Image introuvable : {path.resolve()}")
            with Image.open(path) as img:
                tensors.append(self.preprocess(img.convert("RGB")))

        batch = torch.stack(tensors).to(self.device)
        vectors = self.model.encode_image(batch).float()
        vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return vectors.cpu().tolist()

    def encode_image(self, image_path: str | Path) -> list[float]:
        """Encode et normalise L2 une image locale unique."""
        return self.encode_images([image_path])[0]

    @torch.inference_mode()
    def classify_image_zero_shot(
        self,
        image_path: str | Path,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Classe une image en zero-shot via les prompts descriptifs CLIP."""
        if self._cached_label_vectors is None:
            prompts = [en_prompt for en_prompt, _ in CLIP_ZERO_SHOT_LABELS]
            tokens = self.tokenizer(prompts).to(self.device)
            label_vecs = self.model.encode_text(tokens).float()
            label_vecs = label_vecs / label_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            self._cached_label_vectors = label_vecs

        img_vec = torch.tensor(self.encode_image(image_path), device=self.device).unsqueeze(0)
        logits = (100.0 * img_vec @ self._cached_label_vectors.T).softmax(dim=-1)[0]
        values, indices = torch.topk(logits, k=min(top_k, len(CLIP_ZERO_SHOT_LABELS)))

        return [
            (CLIP_ZERO_SHOT_LABELS[int(idx)][1], round(float(val), 4))
            for val, idx in zip(values, indices)
        ]


class ImageDescriptionGenerator:
    """Génère des descriptions textuelles structurées et indexables des images extraites."""

    def generate_description(
        self,
        source_pdf: str,
        page: int,
        width: int,
        height: int,
        caption_pdf: str,
        clip_tags: list[tuple[str, float]],
        context_snippet: str = "",
    ) -> str:
        """Construit une description factuelle combinant légende PDF, tags CLIP et contexte."""
        tags_text = (
            ", ".join(f"{label} ({score:.0%})" for label, score in clip_tags)
            if clip_tags
            else "Non classifié"
        )
        parts = [
            f"Figure extraite du document '{source_pdf}' à la page {page} (résolution {width}x{height} px).",
            f"Catégories visuelles détectées par CLIP : {tags_text}.",
        ]
        if caption_pdf:
            parts.append(f"Légende détectée dans le PDF : {caption_pdf}")
        if context_snippet:
            parts.append(f"Contexte textuel associé sur la page : {context_snippet}")
        return "\n".join(parts)
