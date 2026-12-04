"""
Lab 36 - A RAG chat app: answers with citations you can open and check.

The pipeline of Labs 31-34 behind a chat window:

    - every answer cites numbered sources; open "Sources" to read exactly what the model was shown
    - the sidebar switches the retriever (vector | bm25 | hybrid | hybrid+rerank), the number of chunks,
      single-shot or agentic answering, and the cloud model or a local OpenVINO model
    - "Add your own documents" indexes .md / .txt files (and .pdf with pypdf) for this session, next to
      the Zefira knowledge base

Setup: the two bge models of Lab 33 and the same .env as Lab 01. The local model option needs
Qwen3-1.7B-int4-ov (the Lab 20 model).

Run from the repo root:
    streamlit run CustomLLM/Custom_lab36_rag_app.py

Exercises:
    - Ask "How many days per week can employees work remotely?" with each retriever. Open the sources: which
      document does each one put first, the current policy or the archived one?
    - Switch to the local model and ask the same question. Nothing leaves the laptop now - what did you trade?
    - Upload a document of your own and ask about it. Then ask something it does not contain.

Behind a corporate proxy with a private Foundry resource: add .openai.azure.com to NO_PROXY (README_Reproduce_Demo.md).
"""
import streamlit as st

from Custom_lab34_agentic_rag import agentic_answer
from rag_core import MODES, Doc, Embedder, Reranker, Retriever, answer, deployment, load_documents, make_chunks

SAMPLES = [
    "How many PTO days do employees get after 3 years?",
    "What does DS-4071 mean and how do I fix it?",
    "How many days per week can employees work remotely?",
    "How many PTO days does the engineering manager who owns DataSync get in 2026?",
    "What is Zefira's stock ticker symbol?",
]

st.set_page_config(page_title="Lab 36 - RAG chat", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding and reranking models...")
def load_models():
    return Embedder(), Reranker()


@st.cache_resource(show_spinner="Indexing the documents...")
def build_index(uploaded):
    """uploaded: a tuple of (file name, text). Streamlit rebuilds the index only when it changes."""
    embedder, reranker = load_models()
    documents = load_documents() + [Doc(name, name, text) for name, text in uploaded]
    return Retriever(make_chunks(documents, "markdown", 500), embedder, reranker, headers=True)


def read_upload(file):
    if file.name.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            st.sidebar.warning(f"{file.name}: pip install pypdf to read PDF files")
            return None
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.getvalue().decode("utf-8", errors="replace")


# ---- sidebar: the knobs of the pipeline ------------------------------------------------------------------
with st.sidebar:
    st.header("Pipeline")
    style = st.radio("Answering", ["single-shot", "agentic"], horizontal=True,
                     help="single-shot: one search, then answer. agentic: the model searches until it is done (Lab 34).")
    mode = st.selectbox("Retriever", MODES, index=MODES.index("hybrid+rerank"), disabled=style == "agentic",
                        help="The agentic mode always uses hybrid+rerank.")
    k = st.slider("Chunks per search", 1, 8, 3)
    model = st.radio("Model", ["cloud", "local"], horizontal=True, disabled=style == "agentic",
                     format_func=lambda m: deployment() if m == "cloud" else "Qwen3-1.7B (on this laptop)")
    st.divider()
    files = st.file_uploader("Add your own documents", type=["md", "txt", "pdf"], accept_multiple_files=True)
    uploaded = tuple((f.name, text) for f in files or [] if (text := read_upload(f)))
    st.divider()
    st.caption("Try one of these")
    clicked = next((q for q in SAMPLES if st.button(q, use_container_width=True)), None)

retriever = build_index(uploaded)
st.title("Zefira knowledge base")
st.caption(f"{len(retriever.chunks)} chunks indexed - {style} - "
           f"{'hybrid+rerank' if style == 'agentic' else mode}, top {k}")


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for n, (label, text, score) in enumerate(sources, start=1):
            st.markdown(f"**[{n}] {label}**" + (f"  ·  score {score:.3f}" if score is not None else ""))
            st.code(text, language="markdown")


# ---- the conversation so far -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])
        if message.get("footer"):
            st.caption(message["footer"])

# ---- one new question ------------------------------------------------------------------------------------
question = st.chat_input("Ask about Zefira's policies, products, pricing or error codes") or clicked
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            if style == "agentic":
                steps = st.status("Searching...", expanded=True)
                result = agentic_answer(question, retriever, k=k, trace=steps.write)
                steps.update(label=f"{len(result['searches'])} searches", state="complete", expanded=False)
                sources = [(chunk.label, chunk.text, None) for chunk in result["sources"]]
                footer = (f"{result['model']} · {len(result['searches'])} searches · "
                          f"{result['input_tokens']} input tokens · {result['seconds']}s")
            else:
                with st.spinner("Retrieving and answering..."):
                    hits = retriever.search(question, k=k, mode=mode)
                    result = answer(question, hits, local=model == "local")
                sources = [(hit.chunk.label, hit.chunk.text, hit.score) for hit in hits]
                tokens = f" · {result['input_tokens']} input tokens" if result["input_tokens"] else ""
                footer = f"{result['model']} · {mode}{tokens} · {result['seconds']}s"
            text = result["answer"]
        except (Exception, SystemExit) as error:     # a missing key or model is shown, not a stack trace
            text, sources, footer = f"Could not answer: {error}", [], ""

        st.markdown(text)
        if sources:
            show_sources(sources)
        if footer:
            st.caption(footer)
    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources, "footer": footer})
