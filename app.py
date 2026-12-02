import datetime
import feedparser
import markdown
import pytz
import requests
import streamlit as st
from google import genai
from google.genai import types

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Redacción Gaming | Generador de Boletines",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CONSTANTES ---
RSS_FEEDS = {
    "Gematsu": "https://www.gematsu.com/feed",
    "VGC": "https://www.videogameschronicle.com/feed/",
    "Eurogamer": "https://www.eurogamer.net/feed",
    "IGN": "https://feeds.feedburner.com/ign/games-all",
}

CURRENCIES = ["USD ($)", "EUR (€)", "COP ($)", "MXN ($)", "ARS ($)", "CLP ($)", "GBP (£)"]
TIMEZONES = [
    "America/Bogota",
    "Europe/Madrid",
    "America/Mexico_City",
    "America/Argentina/Buenos_Aires",
    "America/Santiago",
    "America/New_York",
    "UTC",
]

MESES_ES = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]

RECOMMENDED_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
]


# --- UTILIDADES ---
def get_secret(key: str, default: str = "") -> str:
    """Lee secretos de Streamlit sin fallar si no existe secrets.toml en local."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def check_password() -> bool:
    """Bloqueo opcional por contraseña si APP_PASSWORD está configurado en st.secrets."""
    app_password = get_secret("APP_PASSWORD", "")
    if not app_password:
        return True

    if st.session_state.get("authenticated", False):
        return True

    st.title("🔒 Acceso a la Redacción Gaming")
    pwd = st.text_input("Contraseña de acceso", type="password")
    if st.button("Ingresar", type="primary"):
        if pwd == app_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    return False


def format_date_es(d: datetime.date) -> str:
    return f"{d.day:02d} de {MESES_ES[d.month - 1]} de {d.year}"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_available_models(api_key: str) -> list[str]:
    """Consulta los modelos Gemini habilitados para la API Key actual."""
    if not api_key:
        return FALLBACK_MODELS

    excluded_keywords = (
        "embedding", "imagen", "veo", "aqa", "tts", "audio", "robotics", "lyria"
    )
    available = []

    try:
        client = genai.Client(api_key=api_key)
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.removeprefix("models/")
            lower_name = short_name.lower()

            if "gemini" not in lower_name:
                continue
            if any(bad in lower_name for bad in excluded_keywords):
                continue

            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
            )
            if actions and "generateContent" not in actions:
                continue

            if short_name not in available:
                available.append(short_name)
    except Exception:
        return FALLBACK_MODELS

    if not available:
        return FALLBACK_MODELS

    # Ordena priorizando el modelo recomendado y luego versiones más recientes
    available.sort(reverse=True)
    if RECOMMENDED_MODEL in available:
        available.remove(RECOMMENDED_MODEL)
        available.insert(0, RECOMMENDED_MODEL)

    return available


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_rss_headlines(limit_per_source: int = 6) -> list[dict]:
    """Obtiene titulares recientes de medios prioritarios vía RSS."""
    headlines = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; GamingNewsletterBot/1.0)"}

    for source_name, url in RSS_FEEDS.items():
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:limit_per_source]:
                headlines.append(
                    {
                        "source": source_name,
                        "title": entry.get("title", "Sin título").strip(),
                        "link": entry.get("link", ""),
                        "published": entry.get("published", ""),
                    }
                )
        except Exception:
            continue
    return headlines


def build_prompt(
    target_date: str,
    cadence: str,
    currency: str,
    timezone: str,
    extra_instructions: str,
    rss_context: list[dict],
) -> str:
    period_label = "diario (últimas 24 horas)" if cadence == "Diario (24h)" else "semanal (últimos 7 días)"
    window_text = "últimas 24 horas" if cadence == "Diario (24h)" else "últimos 7 días"

    rss_block = ""
    if rss_context:
        lines = [f"- [{item['source']}] {item['title']} ({item['link']})" for item in rss_context]
        rss_block = (
            "\n\nTITULARES RECIENTES EXTRAÍDOS POR RSS (úsalos como referencia y valida/amplía con búsqueda web):\n"
            + "\n".join(lines)
        )

    extra_block = (
        f"\n\nENFOQUE ADICIONAL DEL EDITOR:\n{extra_instructions.strip()}"
        if extra_instructions.strip()
        else ""
    )

    return f"""
Rol: Actúa como un editor jefe de medios especializados en videojuegos (como IGN, Vandal o Eurogamer) y analista de la industria. Tu tono es profesional, apasionado por el gaming, directo y entretenido, evitando el relleno innecesario (clickbait).

Objetivo: Redactar el boletín {period_label} de noticias de videojuegos correspondiente a la fecha {target_date}, recopilando, filtrando y resumiendo lo más relevante de las {window_text}.

Estructura obligatoria del boletín:
1. **Asunto del correo (3 opciones):** Dame 3 propuestas de títulos atractivos con emojis relevantes y alta tasa de apertura.
2. **La noticia bomba (Titular principal):** Desarrolla en 2 párrafos la noticia más importante del periodo, explicando por qué es relevante para los jugadores o la industria.
3. **Ráfaga de noticias (5-7 puntos):** Resumen en formato bullet points de otras noticias clave (anuncios, retrasos, compras de estudios, parches importantes). Cada punto debe tener un **titular en negrita** y una explicación de máximo 2 líneas.
4. **Lanzamientos destacados:** Lista de los juegos que salen hoy/esta semana, indicando plataformas (PC, PS5, Xbox, Switch/Switch 2) y género.
5. **Radar de ofertas y juegos gratis:** Menciona los juegos gratuitos actuales (Epic Games Store, PS Plus, Game Pass, Prime Gaming) y 2 o 3 descuentos históricos notables en Steam o consolas.
6. **El termómetro de la comunidad (Rumores y Tendencias):** ¿De qué se está hablando en Reddit, X (Twitter) o Twitch? Incluye algún rumor fuerte (aclarando explícitamente que no es oficial) o el juego viral del momento.
7. **Dato curioso o recomendación oculta (Hidden Gem):** Un juego indie poco conocido que esté recibiendo excelentes críticas o una curiosidad histórica del mundo del gaming.
8. **Cierre interactivo:** Una pregunta abierta para que los lectores respondan al correo o comenten.

Reglas de formato y estilo:
- Idioma: Español neutro y natural.
- Usa formato Markdown (negritas, listas, encabezados, separadores `---`) para facilitar la lectura rápida (skimming).
- Utiliza emojis de forma moderada y estratégica como viñetas visuales (🎮, 🔥, 💰, 📅, 🚨).
- Si mencionas fechas, horarios o precios, convierte o expresa en formato **{currency}** y zona horaria **{timezone}**.
- Filtro de calidad: Ignora rumores sin fundamento de fuentes poco fiables y noticias menores sobre microtransacciones cosméticas irrelevantes.
- Fuentes prioritarias a consultar en vivo: Bloomberg (Jason Schreier), Gematsu, VGC, Eurogamer, SteamDB, Epic Games Store y cuentas oficiales de PlayStation, Xbox y Nintendo.
- No inventes noticias, precios ni fechas de lanzamiento. Si un dato exacto no está verificado en tiempo real, indícalo con transparencia o prioriza noticias confirmadas.
{rss_block}
{extra_block}
""".strip()


def generate_newsletter(
    api_key: str,
    model_id: str,
    prompt: str,
    use_search: bool,
    temperature: float,
) -> tuple[str, list[dict]]:
    """Llama a la API de Gemini con soporte opcional de Google Search Grounding."""
    client = genai.Client(api_key=api_key)

    tools = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    config = types.GenerateContentConfig(
        tools=tools,
        temperature=temperature,
    )

    response = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=config,
    )

    text = response.text or "No se generó contenido. Intenta nuevamente."
    sources = []

    try:
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            chunks = getattr(gm, "grounding_chunks", None) if gm else None
            seen_urls = set()
            if chunks:
                for chunk in chunks:
                    web = getattr(chunk, "web", None)
                    uri = getattr(web, "uri", None) if web else None
                    title = getattr(web, "title", None) if web else None
                    if uri and uri not in seen_urls:
                        seen_urls.add(uri)
                        sources.append({"title": title or uri, "url": uri})
    except Exception:
        pass

    return text, sources


def markdown_to_email_html(md_text: str, title: str) -> str:
    """Convierte el boletín Markdown a un documento HTML listo para plataformas de email."""
    body_html = markdown.markdown(md_text, extensions=["extra", "nl2br"])
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #f4f5f7;
      color: #1f2937;
      margin: 0;
      padding: 24px;
      line-height: 1.6;
    }}
    .container {{
      max-width: 680px;
      margin: 0 auto;
      background: #ffffff;
      padding: 32px;
      border-radius: 12px;
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
    }}
    h1, h2, h3 {{ color: #111827; }}
    hr {{ border: none; border-top: 1px solid #e5e7eb; margin: 24px 0; }}
    a {{ color: #4f46e5; text-decoration: none; }}
    ul {{ padding-left: 20px; }}
    li {{ margin-bottom: 8px; }}
  </style>
</head>
<body>
  <div class="container">
    {body_html}
  </div>
</body>
</html>"""


# --- INTERFAZ PRINCIPAL ---
def main():
    if not check_password():
        return

    st.title("🎮 Redacción Gaming | Boletín Automatizado")
    st.caption("Generación editorial en vivo con búsqueda web verificada y radar RSS de medios especializados.")

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("⚙️ Configuración Editorial")

        secret_api_key = get_secret("GEMINI_API_KEY", "")
        if secret_api_key:
            st.success("API Key cargada desde Streamlit Secrets", icon="🔑")
            api_key = secret_api_key
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Obtén tu clave en Google AI Studio (aistudio.google.com).",
            )

        available_models = fetch_available_models(api_key)
        model_id = st.selectbox(
            "Modelo IA (detectados en tu cuenta)",
            options=available_models,
            index=0,
            help="Lista sincronizada automáticamente con tu API Key de Gemini.",
        )

        st.divider()

        cadence = st.radio("Frecuencia del boletín", ["Diario (24h)", "Semanal (7 días)"], index=0)
        timezone_str = st.selectbox("Zona horaria", TIMEZONES, index=0)
        tz = pytz.timezone(timezone_str)
        today_local = datetime.datetime.now(tz).date()
        target_date = st.date_input("Fecha del boletín", value=today_local)
        currency = st.selectbox("Moneda local", CURRENCIES, index=0)

        st.divider()

        use_search = st.toggle("Búsqueda en vivo (Google Search)", value=True)
        use_rss = st.toggle("Inyectar radar RSS (VGC, Eurogamer, Gematsu, IGN)", value=True)
        temperature = st.slider("Creatividad editorial", 0.2, 1.0, 0.65, 0.05)

        extra_instructions = st.text_area(
            "Directrices extra (opcional)",
            placeholder="Ej: Priorizar noticias de PS5 y RPGs, o incluir mención al evento de esta noche.",
            height=90,
        )

    # --- PESTAÑAS ---
    tab_editor, tab_rss = st.tabs(["📰 Generador de Boletín", "📡 Radar RSS en Vivo"])

    rss_items = fetch_rss_headlines() if use_rss else []

    with tab_rss:
        st.subheader("Últimos titulares capturados por RSS")
        col_r1, col_r2 = st.columns([3, 1])
        with col_r2:
            if st.button("🔄 Actualizar RSS", use_container_width=True):
                fetch_rss_headlines.clear()
                st.rerun()

        if not use_rss:
            st.info("Activa el radar RSS en la barra lateral para consultar los feeds.")
        elif not rss_items:
            st.warning("No se pudieron cargar titulares RSS en este momento.")
        else:
            for item in rss_items:
                st.markdown(f"- **[{item['source']}]** [{item['title']}]({item['link']})")

    with tab_editor:
        col_btn, col_info = st.columns([1, 2])
        with col_btn:
            generate_clicked = st.button(
                "🚀 Redactar Boletín Ahora",
                type="primary",
                use_container_width=True,
            )
        with col_info:
            st.markdown(
                f"**Edición:** {cadence} | **Fecha:** `{target_date.strftime('%d/%m/%Y')}` | "
                f"**Moneda:** `{currency}` | **Zona:** `{timezone_str}`"
            )

        if generate_clicked:
            if not api_key:
                st.error("Ingresa tu `GEMINI_API_KEY` en la barra lateral o configúrala en Streamlit Secrets.")
            else:
                formatted_date = format_date_es(target_date)
                prompt = build_prompt(
                    target_date=formatted_date,
                    cadence=cadence,
                    currency=currency,
                    timezone=timezone_str,
                    extra_instructions=extra_instructions,
                    rss_context=rss_items,
                )

                with st.spinner(f"Consultando fuentes con {model_id} y redactando el boletín..."):
                    try:
                        newsletter_md, sources = generate_newsletter(
                            api_key=api_key,
                            model_id=model_id,
                            prompt=prompt,
                            use_search=use_search,
                            temperature=temperature,
                        )
                        st.session_state["newsletter_md"] = newsletter_md
                        st.session_state["sources"] = sources
                        st.session_state["file_slug"] = f"boletin-gaming-{target_date.isoformat()}"
                    except Exception as e:
                        st.error(f"Error al generar el boletín con `{model_id}`: {e}")

        # --- VISUALIZACIÓN Y EXPORTACIÓN ---
        if "newsletter_md" in st.session_state:
            newsletter_md = st.session_state["newsletter_md"]
            sources = st.session_state.get("sources", [])
            file_slug = st.session_state.get("file_slug", "boletin-gaming")

            st.divider()

            email_html = markdown_to_email_html(newsletter_md, title=f"Boletín Gaming - {file_slug}")

            dl_col1, dl_col2, _ = st.columns([1, 1, 2])
            with dl_col1:
                st.download_button(
                    label="⬇️ Descargar Markdown (.md)",
                    data=newsletter_md.encode("utf-8"),
                    file_name=f"{file_slug}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl_col2:
                st.download_button(
                    label="📧 Descargar HTML Email (.html)",
                    data=email_html.encode("utf-8"),
                    file_name=f"{file_slug}.html",
                    mime="text/html",
                    use_container_width=True,
                )

            view_preview, view_raw, view_sources = st.tabs(
                ["👀 Vista previa", "📋 Markdown listo para copiar", f"🔗 Fuentes verificadas ({len(sources)})"]
            )

            with view_preview:
                st.markdown(newsletter_md)

            with view_raw:
                st.code(newsletter_md, language="markdown")

            with view_sources:
                if sources:
                    for src in sources:
                        st.markdown(f"- [{src['title']}]({src['url']})")
                else:
                    st.caption("No se devolvieron metadatos de enlaces web en esta generación.")


if __name__ == "__main__":
    main()
