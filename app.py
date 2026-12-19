"""Step 5 - Interface: Streamlit chat page.   Run:  streamlit run app.py  (or start.bat)"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # fewer threads = less reserved memory (start.bat also sets these)

import hashlib
import html
import re
import threading
import time
from collections import Counter, deque

import pymupdf as fitz
import requests
import streamlit as st

from src.config import settings
from src.generate import answer
from src.ingest import chunk_bytes
from src.llm import get_chat_model
from src.retrieve import Hit, MemoryIndex, Retriever

st.set_page_config(page_title="Manuals Assistant", page_icon="🔧", layout="centered")

DEMO = settings.demo_mode
DEFAULT_MODELS = {"ollama": "llama3.2:3b", "groq": "openai/gpt-oss-120b"}
EXAMPLES = [
    ("Lockout/tagout", "What are the steps of a lockout/tagout procedure?"),
    ("Transformer oil", "How often should transformer oil be sampled?"),
    ("Pump cavitation", "What causes cavitation in centrifugal pumps?"),
    ("Electrical PPE", "What PPE is required for working on energized electrical equipment?"),
]
STOPWORDS = set("what which when where how does is are the for with from that this into should be of a an to in on and or required about".split())
SCOPE_LABELS = {"all": "Everything", "library": "Manuals", "uploads": "My uploads"}

CSS = """
<style>
.block-container {max-width: 940px; padding-top: 2.2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #1F2937;}
[data-testid="stSidebar"] h3 {font-size: .78rem; letter-spacing: .08em; text-transform: uppercase;
  color: #94A3B8; margin: 1.1rem 0 .3rem;}

.hero {border: 1px solid #1F2937; border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;
  background: radial-gradient(1200px 200px at 0% 0%, rgba(245,158,11,.14), transparent 60%), #0F172A;}
.hero-top {display: flex; align-items: center; gap: 14px;}
.hero-icon {width: 46px; height: 46px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, #F59E0B, #B45309); font-size: 24px;}
.hero h1 {font-size: 1.55rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.2;}
.hero p {color: #94A3B8; margin: 4px 0 0; font-size: .92rem;}
.stats {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px;}
.stat {border: 1px solid #1F2937; background: #0B1120; border-radius: 999px; padding: 4px 12px;
  font-size: .78rem; color: #CBD5E1;}
.stat b {color: #F59E0B; font-weight: 600;}
.stat.upl b {color: #38BDF8;}
.demo {font-size: .78rem; color: #94A3B8; margin-top: 12px;}
.demo b {color: #CBD5E1;}

.empty-title {color: #94A3B8; font-size: .85rem; margin: 6px 0 8px;}

.cite {display: inline-block; min-width: 1.35em; text-align: center; font-size: .72em; font-weight: 700;
  padding: 0 .35em; margin: 0 .12em; border-radius: 6px; vertical-align: 2px;
  color: #F59E0B; background: rgba(245,158,11,.12); border: 1px solid rgba(245,158,11,.35);}

.notfound {border: 1px solid rgba(248,113,113,.35); background: rgba(248,113,113,.08);
  border-radius: 12px; padding: 12px 16px; color: #FCA5A5;}
.meta {color: #64748B; font-size: .76rem; margin-top: 6px;}
.rewrite {font-size: .78rem; color: #94A3B8; border-left: 2px solid #334155; padding: 2px 0 2px 10px;
  margin: 0 0 10px;}
.rewrite b {color: #CBD5E1; font-weight: 600;}
.rewrite .q {display: inline-block; margin: 3px 4px 0 0; padding: 1px 8px; border-radius: 999px;
  border: 1px solid #1F2937; background: #0B1120; color: #94A3B8;}

.src {border: 1px solid #1F2937; border-radius: 12px; padding: 12px 14px; margin-bottom: 10px; background: #0F172A;}
.src-head {display: flex; align-items: center; gap: 10px;}
.src-num {flex: none; width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
  font-size: .78rem; font-weight: 700; color: #0B1120; background: #F59E0B;}
.src-title {font-weight: 600; font-size: .9rem; color: #E5E7EB; flex: 1; min-width: 0;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.src-org {font-size: .68rem; font-weight: 700; letter-spacing: .05em; color: #94A3B8;
  border: 1px solid #334155; border-radius: 6px; padding: 1px 6px;}
.src-org.upl {color: #38BDF8; border-color: rgba(56,189,248,.45);}
.page {flex: none; font-size: .74rem; color: #FCD34D; background: rgba(245,158,11,.1);
  border-radius: 999px; padding: 2px 10px;}
.bar {height: 4px; background: #1E293B; border-radius: 2px; margin: 10px 0 8px;}
.bar > div {height: 100%; border-radius: 2px; background: linear-gradient(90deg, #B45309, #F59E0B);}
.snippet {font-size: .85rem; line-height: 1.6; color: #CBD5E1;}
.snippet mark {background: rgba(245,158,11,.25); color: #FDE68A; padding: 0 2px; border-radius: 3px;}

.dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px;}
.status {font-size: .8rem; color: #CBD5E1; padding: 6px 0;}
.doc-row {display: flex; justify-content: space-between; font-size: .78rem; color: #CBD5E1; padding: 3px 0;
  border-bottom: 1px dashed #1F2937;}
.doc-row span:last-child {color: #64748B;}
.upl-row {min-width: 0;}
.upl-name {font-size: .8rem; color: #E5E7EB; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.upl-meta {font-size: .72rem; color: #38BDF8;}
.hint {font-size: .74rem; color: #64748B; margin-top: -4px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- cached resources (shared by all sessions) ----------
@st.cache_resource(show_spinner="Loading search index and models…")
def load_retriever() -> Retriever:
    r = Retriever()
    _ = (r.embedder, r.reranker)  # load both models now so failures surface at startup, not mid-question
    return r


@st.cache_resource
def load_llm(provider: str, model: str):
    return get_chat_model(provider, model)


@st.cache_data
def page_png(source: str, page: int) -> bytes:
    with fitz.open(settings.pdf_dir / source) as doc:
        return doc[page - 1].get_pixmap(dpi=110).tobytes("png")


@st.cache_data(ttl=10, show_spinner=False)
def llm_online(provider: str) -> tuple[bool, str]:
    if provider == "groq":
        key = bool(os.getenv("GROQ_API_KEY"))
        return key, "Groq API key set" if key else "GROQ_API_KEY is missing"
    try:
        requests.get(f"{settings.ollama_base_url}/api/version", timeout=1.5).raise_for_status()
        return True, "Ollama running"
    except Exception:
        return False, "Ollama not running — start it or run start.bat"


@st.cache_resource
def hourly_usage() -> dict:
    """Process-wide question log for the public demo (protects the shared API quota)."""
    return {"lock": threading.Lock(), "times": deque()}


def take_quota() -> str | None:
    """Return an error message if the demo limits are reached, else record the question."""
    if not DEMO:
        return None
    if st.session_state.asked >= settings.demo_questions_per_session:
        return (f"This demo allows {settings.demo_questions_per_session} questions per visit. "
                "Clone the repo to run it without limits.")
    u = hourly_usage()
    with u["lock"]:
        now = time.time()
        while u["times"] and now - u["times"][0] > 86400:
            u["times"].popleft()
        if len(u["times"]) >= settings.demo_questions_per_day:
            return "The demo has reached its daily question limit. Please come back tomorrow."
        if sum(now - t <= 3600 for t in u["times"]) >= settings.demo_questions_per_hour:
            return "The demo is busy right now (hourly limit reached). Please try again later."
        u["times"].append(now)
    st.session_state.asked += 1
    return None


# ---------- per-session state ----------
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploads", MemoryIndex())  # this session's uploaded PDFs, in memory only
ss.setdefault("upload_bytes", {})  # file name -> PDF bytes (for page previews)
ss.setdefault("upload_pages", {})  # file name -> pages indexed
ss.setdefault("uploader_key", 0)
ss.setdefault("asked", 0)
ss.setdefault("upload_notes", [])  # warnings from the last upload, shown after the rerun


# ---------- helpers ----------
def pretty_name(source: str) -> tuple[str, str]:
    """'OSHA_3120_Lockout_Tagout.pdf' -> ('OSHA', '3120 · Lockout Tagout')"""
    stem = re.sub(r"\.pdf$", "", source, flags=re.I)
    parts = stem.split("_")
    has_org = len(parts) > 1 and (parts[0].isupper() or parts[0] == "Army")
    org = parts[0].upper() if has_org else ""
    rest = parts[1:] if has_org else parts
    if len(rest) > 2 and rest[0] == "TM":
        title = f"TM {rest[1]} · " + " ".join(rest[2:])
    elif len(rest) > 1 and rest[0][:1].isdigit():
        title = f"{rest[0]} · " + " ".join(rest[1:])
    else:
        title = " ".join(rest)
    return org, title.strip(" ·")


def query_terms(q: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9/\-]+", q.lower()) if t not in STOPWORDS and len(t) > 2]


def snippet_html(text: str, terms: list[str], width: int = 420) -> str:
    low = text.lower()
    pos = min((low.find(t) for t in terms if t in low), default=0)
    start = max(0, pos - width // 3)
    snip = text[start:start + width].replace("\n", " ")
    snip = ("…" if start else "") + snip + ("…" if start + width < len(text) else "")
    out = html.escape(snip)
    for t in sorted(set(terms), key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(html.escape(t))}\w*)", r"<mark>\1</mark>", out)
    return out


def format_answer(text: str) -> str:
    safe = html.escape(text, quote=False)
    return re.sub(r"\[(\d{1,2})\]", r'<span class="cite">\1</span>', safe)


def hit_page_png(h: Hit) -> bytes | None:
    if not h.uploaded:
        return page_png(h.source, h.page_start)
    data = ss.upload_bytes.get(h.source)
    if data is None:  # the upload was removed after this answer
        return None
    with fitz.open(stream=data, filetype="pdf") as doc:
        return doc[h.page_start - 1].get_pixmap(dpi=110).tobytes("png")


def render_sources(hits: list[Hit], question: str, show_pages: bool):
    terms = query_terms(question)
    scores = [h.score for h in hits]
    lo, hi = min(scores), max(scores)
    with st.expander(f"📚  {len(hits)} source passages", expanded=False):
        for i, h in enumerate(hits, 1):
            org, title = pretty_name(h.source)
            rel = 100 if hi == lo else int(15 + 85 * (h.score - lo) / (hi - lo))
            if h.uploaded:
                org_html = '<span class="src-org upl">UPLOAD</span>'
            else:
                org_html = f'<span class="src-org">{html.escape(org)}</span>' if org else ""
            st.markdown(
                f'<div class="src"><div class="src-head"><div class="src-num">{i}</div>{org_html}'
                f'<div class="src-title" title="{html.escape(h.source)}">{html.escape(title)}</div>'
                f'<div class="page">{h.page_label}</div></div>'
                f'<div class="bar"><div style="width:{rel}%"></div></div>'
                f'<div class="snippet">{snippet_html(h.text, terms)}</div></div>',
                unsafe_allow_html=True,
            )
            if show_pages:
                png = hit_page_png(h)
                if png:
                    st.image(png, caption=f"{h.source} — page {h.page_start}")


def render_rewrite(msg: dict):
    if not (msg.get("standalone") or msg.get("queries")):
        return
    parts = []
    if msg.get("standalone"):
        parts.append(f'↳ Understood as: <b>{html.escape(msg["standalone"])}</b>')
    if msg.get("queries"):
        chips = "".join(f'<span class="q">{html.escape(q)}</span>' for q in msg["queries"])
        parts.append(f'<div>Also searched: {chips}</div>')
    st.markdown(f'<div class="rewrite">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_assistant(msg: dict, show_pages: bool):
    render_rewrite(msg)
    if msg.get("not_found"):
        st.markdown('<div class="notfound">⚠️ <b>Not found in the documents.</b> '
                    'None of the searched documents cover this question.</div>', unsafe_allow_html=True)
    else:
        st.markdown(format_answer(msg["content"]), unsafe_allow_html=True)
    if msg.get("meta"):
        st.markdown(f'<div class="meta">{msg["meta"]}</div>', unsafe_allow_html=True)
    if msg.get("hits"):
        render_sources(msg["hits"], msg.get("standalone") or msg["question"], show_pages)


def chat_history() -> list[tuple[str, str]]:
    """Completed (question, answer) pairs, oldest first, for follow-up rewriting."""
    out, pending = [], None
    for m in ss.messages:
        if m["role"] == "user":
            pending = m["content"]
        elif pending is not None:
            out.append((pending, m["content"]))
            pending = None
    return out


def ingest_uploads(files) -> None:
    retriever = load_retriever()
    for f in files:
        name = f.name
        if name in ss.upload_bytes:
            continue
        if len(ss.upload_bytes) >= settings.upload_max_files:
            ss.upload_notes.append(f"You can upload up to {settings.upload_max_files} PDFs per session.")
            break
        data = f.getvalue()
        if len(data) > settings.upload_max_mb * 1024 * 1024:
            ss.upload_notes.append(f"**{name}** is larger than {settings.upload_max_mb} MB — skipped.")
            continue
        with st.spinner(f"Reading and indexing {name}…"):
            try:
                chunks, pages = chunk_bytes(name, data, settings.upload_max_pages, id_prefix=MemoryIndex.ID_PREFIX)
            except Exception as e:
                ss.upload_notes.append(f"Could not read **{name}**: {e}")
                continue
            if not chunks:
                ss.upload_notes.append(f"**{name}** has no extractable text (scanned PDF?) — skipped.")
                continue
            ss.uploads.add([c.to_dict() for c in chunks], retriever.embedder)
        ss.upload_bytes[name] = data
        ss.upload_pages[name] = pages
    ss.uploader_key += 1  # clear the file widget; the files now live in the session index


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Model")
    if DEMO:
        provider, model = "groq", settings.llm_model if settings.llm_provider == "groq" else DEFAULT_MODELS["groq"]
        st.markdown(f'<div class="status">Groq · <b>{html.escape(model)}</b></div>', unsafe_allow_html=True)
    else:
        provider = st.selectbox("Provider", ["ollama", "groq"],
                                index=0 if settings.llm_provider == "ollama" else 1,
                                format_func=lambda p: {"ollama": "Ollama (local)", "groq": "Groq (cloud)"}[p])
        model = st.text_input("Model name", DEFAULT_MODELS[provider], key=f"model_{provider}")
    ok, status = llm_online(provider)
    st.markdown(f'<div class="status"><span class="dot" style="background:{"#22C55E" if ok else "#EF4444"}"></span>'
                f'{status}</div>', unsafe_allow_html=True)

    st.markdown("### Conversation")
    use_memory = st.toggle("Follow-up memory", value=True,
                           help="Rewrites follow-ups like “what about for fans?” into a complete question "
                                "using the last few turns, before searching.")
    use_expand = st.toggle("Query expansion", value=True,
                           help="The LLM writes 2 extra phrasings in manual terminology; all are searched "
                                "and fused with RRF (multi-query retrieval).")

    st.markdown("### Retrieval")
    mode = st.segmented_control("Search mode", ["hybrid", "vector", "bm25"], default="hybrid",
                                help="Hybrid = semantic vectors + BM25 keywords, fused with RRF.") or "hybrid"
    use_rerank = st.toggle("Cross-encoder reranker", value=True)
    k = st.slider("Passages sent to the LLM", 1, 10, 5)
    show_pages = st.toggle("Show PDF page images", value=False)

    st.markdown("### Your documents")
    files = st.file_uploader("Add a PDF manual", type="pdf", accept_multiple_files=True,
                             key=f"uploader_{ss.uploader_key}", label_visibility="collapsed")
    st.markdown(f'<div class="hint">Indexed for this session only — never stored or shared. '
                f'Max {settings.upload_max_files} files, {settings.upload_max_mb} MB, '
                f'{settings.upload_max_pages} pages each.</div>', unsafe_allow_html=True)
    if files and settings.chunks_path.exists():
        ingest_uploads(files)
        st.rerun()
    while ss.upload_notes:
        st.warning(ss.upload_notes.pop(0))
    for name, n in ss.uploads.sources.items():
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.markdown(f'<div class="upl-row"><div class="upl-name" title="{html.escape(name)}">📄 {html.escape(name)}</div>'
                    f'<div class="upl-meta">{ss.upload_pages.get(name, "?")} pages · {n} passages</div></div>',
                    unsafe_allow_html=True)
        if c2.button("", icon=":material/close:", key=f"rm_{hashlib.md5(name.encode()).hexdigest()[:8]}",
                     help=f"Remove {name}"):
            ss.uploads.remove(name)
            ss.upload_bytes.pop(name, None)
            ss.upload_pages.pop(name, None)
            st.rerun()

    if settings.chunks_path.exists():
        st.markdown("### Knowledge base")
        counts = Counter(c["source"] for c in load_retriever().chunks)
        with st.expander(f"{len(counts)} documents"):
            rows = "".join(f'<div class="doc-row"><span>{html.escape(pretty_name(s)[1] or s)}</span><span>{n}</span></div>'
                           for s, n in sorted(counts.items()))
            st.markdown(rows, unsafe_allow_html=True)

    st.write("")
    if st.button("New conversation", icon=":material/refresh:", use_container_width=True):
        ss.messages = []
        st.rerun()

# ---------- main ----------
if not settings.chunks_path.exists():
    st.error("No index found. Put PDFs in `data/pdfs/` and run `python -m src.index`.")
    st.stop()

retriever = load_retriever()
n_docs = len({c["source"] for c in retriever.chunks})
n_up = len(ss.uploads.sources)

scope = "all"
if n_up:
    scope = st.segmented_control("Search in", list(SCOPE_LABELS), default="all",
                                 format_func=SCOPE_LABELS.get, key="scope") or "all"

upl_stat = f'<span class="stat upl"><b>{n_up}</b> uploaded</span>' if n_up else ""
features = " + ".join(x for x in [mode, "rerank" if use_rerank else "", "multi-query" if use_expand else ""] if x)
demo_html = ""
if DEMO:
    left = max(0, settings.demo_questions_per_session - ss.asked)
    demo_html = (f'<div class="demo">Public demo · <b>{left}</b> questions left this visit · '
                 f'answers by Groq, retrieval runs on this server</div>')
st.markdown(
    f'<div class="hero"><div class="hero-top"><div class="hero-icon">🔧</div><div>'
    f'<h1>Maintenance Manuals Assistant</h1>'
    f'<p>Ask in plain English — answers come only from the manuals, with page citations. '
    f'Upload your own PDF in the sidebar.</p></div></div>'
    f'<div class="stats"><span class="stat"><b>{n_docs}</b> manuals</span>'
    f'<span class="stat"><b>{len(retriever.chunks) + len(ss.uploads):,}</b> passages</span>{upl_stat}'
    f'<span class="stat">search: <b>{features}</b></span>'
    f'<span class="stat">model: <b>{html.escape(model)}</b></span></div>{demo_html}</div>',
    unsafe_allow_html=True,
)

AVATARS = {"user": ":material/person:", "assistant": ":material/engineering:"}

if not ss.messages and "pending" not in ss:
    st.markdown('<div class="empty-title">Try one of these — then ask a follow-up like '
                '“what about for motors?”</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (label, q) in enumerate(EXAMPLES):
        if cols[i % 2].button(f"**{label}**  \n{q}", key=f"ex{i}", use_container_width=True):
            ss.pending = q
            st.rerun()

for m in ss.messages:
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_assistant(m, show_pages)

question = st.chat_input("Ask about a procedure, limit, interval or part number…")
question = question or ss.pop("pending", None)

if question:
    history = chat_history() if use_memory else []
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        blocked = take_quota()
        if blocked:
            st.warning(blocked)
            ss.messages.pop()
            st.stop()
        t0 = time.perf_counter()
        where = {"all": f"{n_docs + n_up} documents", "library": f"{n_docs} manuals",
                 "uploads": f"{n_up} uploaded document{'s' if n_up != 1 else ''}"}[scope]
        with st.spinner(f"Searching {where}…"):
            try:
                ans = answer(question, retriever, load_llm(provider, model), k=k, mode=mode, rerank=use_rerank,
                             history=history, expand=use_expand, uploads=ss.uploads, scope=scope,
                             rewriter=load_llm(provider, settings.rewrite_model) if settings.rewrite_model and provider == "groq" else None)
            except Exception as e:
                err = str(e)
                if "10061" in err or "refused" in err.lower() or "connect" in err.lower():
                    hint = ("**Can't reach Ollama.** Start it from the Start menu or run `start.bat`."
                            if provider == "ollama" else "**Can't reach Groq.** Check your internet connection.")
                elif provider == "groq" and ("401" in err or "404" in err or "api_key" in err.lower()):
                    hint = "**Groq rejected the request.** Check `GROQ_API_KEY` and the model name."
                elif provider == "groq" and "429" in err:
                    hint = "**Groq rate limit reached.** Wait a minute and try again."
                else:
                    hint = "**Something failed while answering.** If memory is low, close other programs and restart the app."
                st.error(f"{hint}\n\nDetails: `{err[:300]}`")
                ss.messages.pop()
                st.stop()
        msg = {"role": "assistant", "content": ans.text, "question": question,
               "standalone": ans.standalone if ans.rewritten else "", "queries": ans.queries,
               "not_found": ans.not_found, "hits": [] if ans.not_found else ans.hits,
               "meta": f"{time.perf_counter() - t0:.1f}s · {model} · {features}"
                       + (f" · {SCOPE_LABELS[scope].lower()}" if scope != "all" else "")}
        render_assistant(msg, show_pages)
    ss.messages.append(msg)
