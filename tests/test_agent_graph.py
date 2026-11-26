"""Tests déterministes du graphe LangGraph ReAct (MIND <-> BODY) sans appel réseau."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from maintidoc_rag.agent import MaintiDocAgent, ToolDecision
from maintidoc_rag.config import Settings
from maintidoc_rag.models import IndexedDocumentInfo, RetrievedItem


class FakeToolCallingLLM(BaseChatModel):
    """LLM factice déterministe simulant les réponses tool_calls et finales."""

    responses: list[AIMessage]
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self.responses[min(self._idx, len(self.responses) - 1)]
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class StubStore:
    """Stub de store documentaire pour tests unitaires."""

    def list_documents(self) -> list[IndexedDocumentInfo]:
        return []


class StubRetriever:
    """Stub de retriever multimodal retournant des résultats contrôlés."""

    def __init__(self) -> None:
        self.store = StubStore()

    def search_text(self, query: str, k: int = 4, document_id: str | None = None):
        return [
            RetrievedItem(
                id="doc1:text_p2_1",
                modality="texte",
                source_pdf="attention is all you need.pdf",
                page=2,
                element_id="text_p2_1",
                content="The Transformer uses stacked self-attention and point-wise fully connected layers.",
                score=0.88,
            )
        ]

    def search_tables(self, query: str, k: int = 3, document_id: str | None = None):
        return [
            RetrievedItem(
                id="doc1:table_p8_1",
                modality="tableau",
                source_pdf="attention is all you need.pdf",
                page=8,
                element_id="table_p8_1",
                content="| Model | EN-DE BLEU |\n| --- | --- |\n| Transformer (big) | 28.4 |",
                score=0.91,
            )
        ]

    def search_images(
        self,
        query_text: str | None = None,
        query_image_path: str | None = None,
        k: int = 3,
        document_id: str | None = None,
    ):
        return []

    def search_hybrid(
        self,
        query_text: str,
        query_image_path: str | None = None,
        k: int = 6,
        document_id: str | None = None,
    ):
        return self.search_text(query_text) + self.search_tables(query_text)


def test_agent_react_loop_executes_tool_and_collects_traces() -> None:
    """Vérifie le passage MIND -> BODY -> MIND -> END et la collecte des sources."""
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "rechercher_tableaux_pdf",
                        "args": {"requete": "Transformer BLEU WMT 2014", "k": 2},
                    }
                ],
            ),
            AIMessage(
                content="Le modèle Transformer (big) atteint 28.4 BLEU en EN-DE [attention is all you need.pdf, p. 8]."
            ),
        ]
    )
    settings = Settings(max_tool_calls=4, recursion_limit=12)
    agent = MaintiDocAgent(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        llm=fake_llm,
    )

    resp = agent.ask("Quel est le score BLEU du Transformer big ?")
    assert "28.4" in resp.answer
    assert len(resp.tool_traces) == 1
    assert resp.tool_traces[0].name == "rechercher_tableaux_pdf"
    assert len(resp.tables) == 1
    assert resp.sources[0].page == 8


def test_agent_respects_max_tool_calls_budget() -> None:
    """Vérifie que le graphe s'arrête proprement quand `max_tool_calls` est atteint."""
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "rechercher_texte_pdf",
                        "args": {"requete": "encoder decoder"},
                    }
                ],
            ),
            AIMessage(
                content="Synthèse finale respectant le budget [attention is all you need.pdf, p. 2]."
            ),
        ]
    )
    settings = Settings(max_tool_calls=1, recursion_limit=12)
    agent = MaintiDocAgent(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        llm=fake_llm,
    )

    resp = agent.ask("Explique l'architecture Transformer.")
    assert len(resp.tool_traces) == 1
    assert "Synthèse finale" in resp.answer


def test_tool_decision_schema_and_arg_builder() -> None:
    """Vérifie le schéma Pydantic ToolDecision et la normalisation des arguments."""
    decision = ToolDecision(action="rechercher_tableaux_pdf", requete="BLEU Table 2")
    assert decision.action == "rechercher_tableaux_pdf"
    args = MaintiDocAgent._build_tool_args(
        decision.action,
        decision.requete,
        "Quels sont les scores BLEU ?",
        None,
    )
    assert args == {"requete": "BLEU Table 2", "k": 2}

    fallback_args = MaintiDocAgent._build_tool_args(
        "rechercher_texte_pdf",
        "explications/architecture",
        "Comment fonctionne le Transformer ?",
        None,
    )
    assert fallback_args == {"requete": "Comment fonctionne le Transformer ?", "k": 3}
