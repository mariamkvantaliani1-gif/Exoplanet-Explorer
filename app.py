import os
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent import build_graph

st.set_page_config(
    page_title="Exoplanet & Study Assistant",
    page_icon="🪐",
    layout="wide",
)

# GROQ_API_KEY წაკითხვა graph-ის აწყობამდე
if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"

if "graph" not in st.session_state:
    try:
        st.session_state.graph = build_graph()
    except Exception as e:
        st.error(f"Graph build error: {e}")
        st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_approval" not in st.session_state:
    st.session_state.pending_approval = None


def _extract_interrupt(result: dict):
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _extract_last_ai_message(result: dict) -> str:
    msgs = result.get("messages", [])
    for m in reversed(msgs):
        m_type = getattr(m, "type", None)
        content = getattr(m, "content", None)
        if m_type == "ai" and content:
            return content if isinstance(content, str) else str(content)
        if isinstance(m, tuple) and m[0] in ("assistant", "ai"):
            return str(m[1])
    return ""


def _friendly_error(exc: Exception) -> str:
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "quota" in text or "limit" in text:
        return "⚠️ მოდელის API ლიმიტი ამოიწურა. გთხოვთ, სცადოთ მოგვიანებით."
    if "api_key" in text or "401" in text or "authentication" in text:
        return "⚠️ GROQ_API_KEY არასწორია ან არ არის მითითებული Streamlit Secrets-ში."
    return f"⚠️ შეცდომა: {exc}"


st.title("🪐 Exoplanet & Study Assistant")
st.write("გეხმარება ეგზოპლანეტების ძიებაში, დავალებების მართვაში, ამინდისა და წიგნების მოძიებაში, ვიკიპედიის ცნობების პოვნასა და თარგმანში ქართულად და ინგლისურად.")

with st.sidebar:
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    if st.button("ახალი საუბარი"):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_approval = None
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# დადასტურების / უარის ღილაკები interrupt()-ის დროს
if st.session_state.pending_approval is not None:
    with st.chat_message("assistant"):
        st.warning(f"დადასტურება საჭიროა: {st.session_state.pending_approval}")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ დადასტურება", key="approve_action", use_container_width=True):
                try:
                    with st.spinner("სრულდება..."):
                        res = st.session_state.graph.invoke(Command(resume=True), config=config)
                    st.session_state.pending_approval = _extract_interrupt(res)
                    reply = _extract_last_ai_message(res)
                    if reply:
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    st.rerun()
                except Exception as e:
                    st.session_state.pending_approval = None
                    st.error(_friendly_error(e))
        with col2:
            if st.button("❌ უარი", key="reject_action", use_container_width=True):
                try:
                    with st.spinner("მუშავდება..."):
                        res = st.session_state.graph.invoke(Command(resume=False), config=config)
                    st.session_state.pending_approval = _extract_interrupt(res)
                    reply = _extract_last_ai_message(res)
                    if reply:
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    st.rerun()
                except Exception as e:
                    st.session_state.pending_approval = None
                    st.error(_friendly_error(e))

user_text = st.chat_input("დაწერე შეტყობინება...")
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    try:
        with st.chat_message("assistant"):
            with st.spinner("აგენტი პასუხობს..."):
                res = st.session_state.graph.invoke(
                    {"messages": [HumanMessage(content=user_text)]},
                    config=config,
                )
            intr = _extract_interrupt(res)
            if intr is not None:
                st.session_state.pending_approval = str(intr)
                st.rerun()
            else:
                reply = _extract_last_ai_message(res) or "პასუხი დაბრუნდა."
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
    except Exception as e:
        err = _friendly_error(e)
        st.error(err)
        st.session_state.messages.append({"role": "assistant", "content": err})
