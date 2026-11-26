"""Capture automatiquement 6 captures d'écran réelles de l'interface Streamlit MaintiDoc."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

APP_URL = "http://127.0.0.1:8501"
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def _wait_streamlit_idle(page: Page, timeout_s: float = 90.0) -> None:
    """Attend la fin complète de tout rerun Streamlit (disparition du bouton Stop et des spinners)."""
    time.sleep(1.0)
    deadline = time.time() + timeout_s
    stable_ticks = 0
    while time.time() < deadline:
        stop_btn = page.locator('button:has-text("Stop")').count()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        if stop_btn == 0 and spinners == 0:
            stable_ticks += 1
            if stable_ticks >= 2:
                return
        else:
            stable_ticks = 0
        time.sleep(0.6)


def _scroll_top(page: Page) -> None:
    """Remonte la zone principale et la sidebar tout en haut."""
    page.evaluate(
        """
        () => {
            for (const sel of ['[data-testid="stAppViewContainer"]', '[data-testid="stMain"]', '[data-testid="stSidebar"] > div', 'section.main']) {
                const el = document.querySelector(sel);
                if (el) el.scrollTop = 0;
            }
            window.scrollTo(0, 0);
        }
        """
    )


def _clear_chat(page: Page) -> None:
    """Efface l'historique et attend la disparition des messages."""
    btn = page.get_by_role("button", name="🗑️ Effacer la conversation")
    btn.scroll_into_view_if_needed()
    btn.click()
    _wait_streamlit_idle(page, timeout_s=30.0)
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if page.locator('[data-testid="stChatMessage"]').count() == 0:
            break
        time.sleep(0.3)
    _wait_streamlit_idle(page, timeout_s=15.0)


def _ask_demo_button(
    page: Page,
    button_name: str,
    expected_user_snippet: str,
    screenshot_name: str,
    scroll_main_px: int = 0,
) -> None:
    """Déclenche une question de démonstration, attend la réponse complète et capture."""
    _clear_chat(page)
    btn = page.get_by_role("button", name=button_name)
    btn.scroll_into_view_if_needed()
    btn.click()

    # Attend l'apparition du message utilisateur spécifique puis de la réponse assistant
    page.get_by_text(expected_user_snippet).first.wait_for(timeout=60000)
    page.locator('[data-testid="stChatMessage"]').nth(1).wait_for(timeout=300000)
    _wait_streamlit_idle(page, timeout_s=300.0)

    # Attend que la ligne de latence/mode apparaisse (garantit le rendu complet des détails)
    page.get_by_text("Latence :").first.wait_for(timeout=180000)
    _wait_streamlit_idle(page, timeout_s=45.0)

    if scroll_main_px > 0:
        page.evaluate(
            f"""
            () => {{
                for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]']) {{
                    const el = document.querySelector(sel);
                    if (el && el.scrollHeight > el.clientHeight) el.scrollTop = {scroll_main_px};
                }}
            }}
            """
        )
    else:
        _scroll_top(page)

    time.sleep(0.8)
    page.screenshot(path=str(OUT_DIR / screenshot_name), full_page=False)
    print(f"Capture enregistrée : {screenshot_name}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 1180},
            device_scale_factor=1.25,
        )
        page = context.new_page()
        print("Ouverture de Streamlit...", flush=True)
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60000)
        page.get_by_text("PGVector connecté").first.wait_for(timeout=120000)
        page.get_by_text("Ollama actif").first.wait_for(timeout=60000)
        _wait_streamlit_idle(page, timeout_s=60.0)
        print("Interface prête : PGVector connecté et Ollama actif.", flush=True)

        # 1. Accueil + sidebar PGVector connecté (haut de la sidebar)
        _clear_chat(page)
        _scroll_top(page)
        time.sleep(0.6)
        page.screenshot(path=str(OUT_DIR / "01_accueil_sidebar_pgvector.png"), full_page=False)
        print("Capture enregistrée : 01_accueil_sidebar_pgvector.png", flush=True)

        # 2. Question texte (Architecture)
        _ask_demo_button(
            page,
            "📄 Architecture Transformer",
            "architecture encodeur-décodeur",
            "02_demo_question_texte.png",
            scroll_main_px=150,
        )

        # 3. Question tableau chiffré (Scores BLEU Table 2)
        _ask_demo_button(
            page,
            "📊 Scores BLEU (Tableau 2)",
            "scores BLEU",
            "03_demo_question_tableau_bleu.png",
            scroll_main_px=0,
        )

        # 4. Question multimodale (Figures Attention CLIP + descriptions)
        _ask_demo_button(
            page,
            "🖼️ Figures Attention (Multimodal)",
            "Scaled Dot-Product Attention",
            "04_demo_question_multimodale_figures.png",
            scroll_main_px=420,
        )

        # 5. Question hors corpus (Abstention)
        _ask_demo_button(
            page,
            "🛡️ Hors corpus (Abstention)",
            "GPT-4",
            "05_demo_abstention_hors_corpus.png",
            scroll_main_px=0,
        )

        # 6. Onglet Explorateur Multimodal & PGVector
        page.get_by_role("tab", name="🗄️ Explorateur Multimodal & PGVector").click()
        page.get_by_text("État de la base PostgreSQL / PGVector").first.wait_for(timeout=30000)
        _wait_streamlit_idle(page, timeout_s=30.0)
        _scroll_top(page)
        time.sleep(0.8)
        page.screenshot(path=str(OUT_DIR / "06_explorateur_pgvector_multimodal.png"), full_page=False)
        print("Capture enregistrée : 06_explorateur_pgvector_multimodal.png", flush=True)

        browser.close()
        print("Toutes les captures sont terminées !", flush=True)


if __name__ == "__main__":
    main()
