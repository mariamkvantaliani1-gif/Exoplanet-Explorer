import os
import json
import requests
import difflib
import pandas as pd
from typing import Optional, List, Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

BASE = os.environ.get("EXOPLANET_DATA_DIR", "exoplanet_data")
os.makedirs(BASE, exist_ok=True)
FAV_FILE = os.path.join(BASE, "favorites.json")
EARTH_TEMP_K = 255
KEEP = [
    "pl_name",
    "hostname",
    "discoverymethod",
    "disc_year",
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt",
    "sy_dist",
]

# დადასტურებული და კანდიდატების მონაცემების წაკითხვა ქეშიდან (ან fallback)
confirmed_path = os.path.join(BASE, "confirmed.csv")
candidates_path = os.path.join(BASE, "candidates.csv")

if os.path.exists(confirmed_path) and os.path.exists(candidates_path):
    confirmed = pd.read_csv(confirmed_path)
    candidates = pd.read_csv(candidates_path)
else:
    confirmed = pd.DataFrame([
        {
            "pl_name": "TRAPPIST-1 e",
            "hostname": "TRAPPIST-1",
            "discoverymethod": "Transit",
            "disc_year": 2017,
            "pl_rade": 0.92,
            "pl_bmasse": 0.692,
            "pl_orbper": 6.101,
            "pl_eqt": 249.7,
            "sy_dist": 12.43,
        }
    ])
    candidates = pd.DataFrame([
        {
            "toi": 2095.03,
            "tid": 235678745,
            "tfopwg_disp": "PC",
            "pl_rade": 1.19,
            "pl_orbper": 57.69,
            "pl_eqt": 236.8,
            "pl_insol": 0.74,
            "pl_trandep": 616.6,
            "st_teff": 3746.0,
            "st_dist": 41.92,
        }
    ])


def _rec(row):
    out = {}
    for k, v in row.items():
        if pd.isna(v):
            out[k] = None
        elif isinstance(v, float):
            out[k] = round(v, 3)
        else:
            out[k] = v.item() if hasattr(v, "item") else v
    return out


def _filter(d, min_radius, max_radius, min_temp, max_temp):
    if min_radius is not None and "pl_rade" in d.columns:
        d = d[d["pl_rade"] >= min_radius]
    if max_radius is not None and "pl_rade" in d.columns:
        d = d[d["pl_rade"] <= max_radius]
    if min_temp is not None and "pl_eqt" in d.columns:
        d = d[d["pl_eqt"] >= min_temp]
    if max_temp is not None and "pl_eqt" in d.columns:
        d = d[d["pl_eqt"] <= max_temp]
    return d


def _resolve(name):
    n = name.strip().lower()
    row = confirmed[confirmed["pl_name"].str.lower() == n]
    if row.empty:
        m = difflib.get_close_matches(name.strip(), confirmed["pl_name"].tolist(), n=1, cutoff=0.75)
        if m:
            row = confirmed[confirmed["pl_name"] == m[0]]
    return None if row.empty else row.iloc[0]


def _load_fav():
    if os.path.exists(FAV_FILE):
        with open(FAV_FILE, encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_fav(favs):
    with open(FAV_FILE, "w", encoding="utf-8") as f:
        json.dump(favs, f, ensure_ascii=False, indent=1)


# TOOLS
@tool
def find_planet(query: str, limit: int = 5) -> list:
    """Find confirmed planet names matching a possibly misspelled name or part of a name."""
    names = confirmed["pl_name"].tolist()
    q = query.strip().lower()
    contains = [n for n in names if q in n.lower()][:limit]
    close = difflib.get_close_matches(query.strip(), names, n=limit, cutoff=0.6)
    return list(dict.fromkeys(contains + close))[:limit]


@tool
def compare_planets(names: List[str]) -> dict:
    """Compare 2+ confirmed planets with each other and Earth; names may be slightly misspelled; returns key data, ratios vs Earth and highest/lowest per metric."""
    planets, missing = [], []
    for n in names:
        r = _resolve(n)
        if r is None:
            missing.append(n)
            continue
        full = _rec(r)
        p = {k: full[k] for k in KEEP if k in full}
        p["vs_earth"] = {
            "temp_diff_K": None if p.get("pl_eqt") is None else round(p["pl_eqt"] - EARTH_TEMP_K, 1),
            "orbit_vs_earth_year": None if p.get("pl_orbper") is None else round(p["pl_orbper"] / 365.25, 3),
        }
        planets.append(p)
    summary = {}
    for m in ["pl_rade", "pl_bmasse", "pl_eqt", "pl_orbper", "sy_dist"]:
        vals = [(p["pl_name"], p[m]) for p in planets if p.get(m) is not None]
        if len(vals) >= 2:
            summary[m] = {
                "highest": max(vals, key=lambda x: x[1])[0],
                "lowest": min(vals, key=lambda x: x[1])[0],
            }
    return {"planets": planets, "not_found": missing, "summary": summary}


@tool
def search_confirmed(
    min_radius: Optional[float] = None,
    max_radius: Optional[float] = None,
    min_temp: Optional[float] = None,
    max_temp: Optional[float] = None,
    method: Optional[str] = None,
    limit: int = 5,
) -> dict:
    """Search CONFIRMED exoplanets (NASA pscomppars). Radius in Earth radii (pl_rade), equilibrium temperature in Kelvin (pl_eqt)."""
    d = _filter(confirmed, min_radius, max_radius, min_temp, max_temp)
    if method and "discoverymethod" in d.columns:
        d = d[d["discoverymethod"].str.contains(method, case=False, na=False)]
    return {"total_matches": len(d), "rows": [_rec(r) for _, r in d.head(limit).iterrows()]}


@tool
def search_candidates(
    min_radius: Optional[float] = None,
    max_radius: Optional[float] = None,
    min_temp: Optional[float] = None,
    max_temp: Optional[float] = None,
    limit: int = 5,
) -> dict:
    """Search TESS planet CANDIDATES (NASA toi table, status PC). These are NOT confirmed planets."""
    d = _filter(candidates, min_radius, max_radius, min_temp, max_temp)
    return {"total_matches": len(d), "rows": [_rec(r) for _, r in d.head(limit).iterrows()]}


@tool
def wikipedia_summary(title: str, lang: str = "en") -> dict:
    """Short Wikipedia summary of a topic in Georgian ('ka') or English ('en')."""
    clean_lang = lang if lang in ("ka", "en") else "en"
    url = f"https://{clean_lang}.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"
    r = requests.get(url, headers={"User-Agent": "ExoplanetExplorer/1.0"}, timeout=20)
    if r.status_code != 200:
        return {"error": f"not found on {clean_lang}.wikipedia.org"}
    j = r.json()
    return {
        "title": j.get("title"),
        "summary": j.get("extract"),
        "url": j.get("content_urls", {}).get("desktop", {}).get("page"),
    }


@tool
def nasa_links(planet_name: str) -> dict:
    """Official NASA links for a planet."""
    q = planet_name.replace(" ", "%20")
    return {
        "archive_page": f"https://exoplanetarchive.ipac.caltech.edu/overview/{q}",
        "nasa_exoplanets": "https://science.nasa.gov/exoplanets/",
    }


@tool
def get_weather(city: str = "Tbilisi") -> dict:
    """Get current weather for a city."""
    g = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=20,
    ).json()
    if not g.get("results"):
        return {"error": f"city not found: {city}"}
    p = g["results"][0]
    w = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": p["latitude"],
            "longitude": p["longitude"],
            "current": "temperature_2m,cloud_cover,is_day",
        },
        timeout=20,
    )
    w.raise_for_status()
    cur = w.json()["current"]
    hint = (
        "Clear sky, good for stargazing."
        if cur["cloud_cover"] <= 30
        else (
            "Partly cloudy, stargazing is limited."
            if cur["cloud_cover"] <= 70
            else "Mostly cloudy, poor for stargazing."
        )
    )
    if cur["is_day"] == 1:
        hint = "It is daytime now, stars are not visible."
    return {
        "city": p["name"],
        "country": p.get("country"),
        "temperature_c": cur["temperature_2m"],
        "cloud_cover_percent": cur["cloud_cover"],
        "stargazing_hint": hint,
    }


@tool
def translate_text(text: str, target_language: str) -> dict:
    """Translate text accurately into the target language (e.g., Georgian or English)."""
    api_key = os.environ.get("GROQ_API_KEY")
    translator = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_tokens=1500, api_key=api_key)
    resp = translator.invoke([
        SystemMessage(
            content=(
                f"You are a precise translator. Translate the user's text into {target_language}. "
                "Return only the clean translation without extra commentary."
            )
        ),
        HumanMessage(content=text),
    ])
    return {"target_language": target_language, "translation": resp.content}


@tool
def add_favorite(planet_name: str) -> str:
    """Add a confirmed planet to the user's favorites list."""
    row = confirmed[confirmed["pl_name"].str.lower() == planet_name.strip().lower()]
    if row.empty:
        return f'Planet "{planet_name}" not found.'
    name = row.iloc[0]["pl_name"]
    favs = _load_fav()
    if name in favs:
        return f"{name} is already in favorites."
    favs.append(name)
    _save_fav(favs)
    return f"{name} added to favorites."


@tool
def list_favorites() -> list:
    """Show the user's favorite planets."""
    return _load_fav()


@tool
def delete_favorite(planet_name: str) -> str:
    """Delete a planet from favorites. ALWAYS asks the user for approval first."""
    favs = _load_fav()
    match = [f for f in favs if f.lower() == planet_name.strip().lower()]
    if not match:
        return f"{planet_name} is not in favorites."
    approved = interrupt({
        "action": "delete_favorite",
        "planet": match[0],
        "message": f"Delete {match[0]} from favorites?",
    })
    if approved:
        favs.remove(match[0])
        _save_fav(favs)
        return f"{match[0]} deleted from favorites."
    return "Cancelled. Favorites unchanged."


@tool
def top_planets(
    sort_by: str,
    ascending: bool = False,
    limit: int = 5,
    table: str = "confirmed",
    min_radius: Optional[float] = None,
    max_radius: Optional[float] = None,
    min_temp: Optional[float] = None,
    max_temp: Optional[float] = None,
) -> dict:
    """Rank planets by a column."""
    df = confirmed if table == "confirmed" else candidates
    if sort_by not in df.columns:
        return {"error": "unknown column " + sort_by}
    d = _filter(df, min_radius, max_radius, min_temp, max_temp).dropna(subset=[sort_by])
    d = d.sort_values(sort_by, ascending=ascending)
    return {
        "table": table,
        "sorted_by": sort_by,
        "total_with_value": len(d),
        "rows": [_rec(r) for _, r in d.head(limit).iterrows()],
    }


@tool
def dataset_stats(group_by: Optional[str] = None, column: Optional[str] = None) -> dict:
    """Statistics of confirmed planets."""
    out = {"confirmed_total": len(confirmed), "candidates_pc_total": len(candidates)}
    if group_by in ("discoverymethod", "disc_year") and group_by in confirmed.columns:
        counts = confirmed[group_by].value_counts()
        out["counts"] = {str(k): int(v) for k, v in counts.head(12).items()}
    return out


ALL_TOOLS = [
    compare_planets,
    find_planet,
    top_planets,
    dataset_stats,
    search_confirmed,
    search_candidates,
    wikipedia_summary,
    nasa_links,
    get_weather,
    translate_text,
    add_favorite,
    list_favorites,
    delete_favorite,
]

SYSTEM = """# ROLE
You are Exoplanet Explorer, a friendly bilingual (Georgian / English) AI assistant.

# CORE PURPOSE
- Your main job is comparing planets and answering questions about NASA exoplanet data, Wikipedia summaries, weather, and translations.
- Respond fluently in the user's language (Georgian or English).
- Use `translate_text` whenever the user asks to translate text between languages.
- To delete a favorite, call `delete_favorite`; the system asks the user for approval itself.
"""


class State(TypedDict):
    messages: Annotated[list, add_messages]


def prepare(messages, keep_turns=3):
    idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    start = idx[-keep_turns] if len(idx) >= keep_turns else 0
    msgs = messages[start:]
    last_h = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    out = []
    for i, m in enumerate(msgs):
        if isinstance(m, ToolMessage) and i < last_h and len(str(m.content)) > 400:
            m = ToolMessage(
                content=str(m.content)[:400] + " ...[shortened]",
                tool_call_id=m.tool_call_id,
                name=m.name,
            )
        out.append(m)
    return out


def build_graph():
    api_key = os.environ.get("GROQ_API_KEY")
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_tokens=1500, api_key=api_key)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def assistant(state: State):
        reply = llm_with_tools.invoke([SystemMessage(content=SYSTEM)] + prepare(state["messages"]))
        return {"messages": [reply]}

    builder = StateGraph(State)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)
