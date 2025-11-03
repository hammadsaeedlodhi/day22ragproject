import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain primitives
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ── Setup ──────────────────────────────────────────────────────────────────────
load_dotenv()
st.set_page_config(page_title="💼 Business Solution and Services PDFs QA", layout="wide")
st.title("💼 Business Solution and Services PDFs QA")

# ── Sidebar Configuration ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key_input = st.text_input("Groq API Key", type="password")
    st.caption("Upload business-related PDFs → Ask questions → Get context-based answers")

    uploaded_files = st.file_uploader("📚 Upload PDF files", type="pdf", accept_multiple_files=True)

    # Sidebar status area
    status_placeholder = st.empty()
    progress_bar = st.progress(0)

# ── API Key Handling ───────────────────────────────────────────────────────────
api_key = api_key_input or os.getenv("GROQ_API_KEY")
if not api_key:
    st.sidebar.warning("🔑 Please enter your Groq API Key (or set GROQ_API_KEY in .env).")
    st.stop()

# ── Initialize LLM and Embeddings ─────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(groq_api_key=api_key, model_name="openai/gpt-oss-20b")

# ── Build vectorstore only once after upload ──────────────────────────────────
if uploaded_files and "vectorstore" not in st.session_state:
    status_placeholder.info("📥 Loading and processing uploaded PDFs...")
    progress_bar.progress(0.1)

    all_docs = []
    tmp_paths = []
    total_files = len(uploaded_files)

    for i, pdf in enumerate(uploaded_files, start=1):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(pdf.getvalue())
        tmp.close()
        tmp_paths.append(tmp.name)

        loader = PyPDFLoader(tmp.name)
        docs = loader.load()
        for d in docs:
            d.metadata["source_file"] = pdf.name
        all_docs.extend(docs)

        progress_bar.progress(0.2 + (i / total_files) * 0.3)

    # Clean up temporary files
    for p in tmp_paths:
        try:
            os.unlink(p)
        except Exception:
            pass

    status_placeholder.info("🔍 Model is getting training on Company,s Data Please wait...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(all_docs)
    progress_bar.progress(0.7)

    vectorstore = Chroma.from_documents(splits, embeddings)
    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20})

    # Store in session state (persist)
    st.session_state.vectorstore = vectorstore
    st.session_state.retriever = retriever
    st.session_state.docs_loaded = True

    progress_bar.progress(1.0)
    status_placeholder.success(f"✅ Processed {len(all_docs)} pages and indexed {len(splits)} chunks.")
    progress_bar.empty()

elif not uploaded_files:
    st.sidebar.info("📂 Please upload one or more PDFs to begin.")
    st.stop()

elif "vectorstore" not in st.session_state:
    st.sidebar.warning("⚠️ Please re-upload your PDFs to initialize embeddings.")
    st.stop()

# ── Helper: join document text ────────────────────────────────────────────────
def _join_docs(docs, max_chars=7000):
    chunks, total = [], 0
    for d in docs:
        piece = d.page_content
        if total + len(piece) > max_chars:
            break
        chunks.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(chunks)

# ── Prompts ───────────────────────────────────────────────────────────────────
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that rewrites the user's latest question into a "
     "standalone search query, using the chat history for context. "
     "Return only the rewritten query, no preamble."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a STRICT RAG assistant. You MUST answer using only the provided context.\n"
     "If the context does not contain the answer, then reply exactly: "
     "'Out of scope - not found in provided documents.'\n"
     "Do NOT use outside knowledge.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ── Chat History ──────────────────────────────────────────────────────────────
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

# ── Chat Interface ────────────────────────────────────────────────────────────
session_id = st.text_input("🆔 Session ID", value="default_session")
history = get_history(session_id)

# Display chat history
for msg in history.messages:
    if msg.type == "human":
        st.chat_message("user").write(msg.content)
    elif msg.type == "ai":
        st.chat_message("assistant").write(msg.content)

user_q = st.chat_input("💬 Ask a question about your business solution or services...")

if user_q:
    retriever = st.session_state.retriever

    # Rewrite query
    status_placeholder.info("✍️ Rewriting your question for retrieval...")
    rewrite_msgs = contextualize_q_prompt.format_messages(chat_history=history.messages, input=user_q)
    try:
        standalone_q = llm.invoke(rewrite_msgs).content.strip()
    except Exception as e:
        st.error(f"LLM rewrite error: {e}")
        st.stop()

    # Retrieve docs
    status_placeholder.info("📄 Retrieving relevant document sections...")
    docs = retriever.invoke(standalone_q)
    if not docs:
        st.chat_message("assistant").write("Out of scope - not found in provided documents.")
        history.add_user_message(user_q)
        history.add_ai_message("Out of scope - not found in provided documents.")
        st.stop()

    # Build context and query LLM
    context_str = _join_docs(docs)
    qa_msgs = qa_prompt.format_messages(chat_history=history.messages, input=user_q, context=context_str)

    status_placeholder.info("🤖 Generating answer using context...")
    try:
        answer = llm.invoke(qa_msgs).content
    except Exception as e:
        st.error(f"LLM answer error: {e}")
        st.stop()

    # Display + record chat
    st.chat_message("user").write(user_q)
    st.chat_message("assistant").write(answer)
    history.add_user_message(user_q)
    history.add_ai_message(answer)

    status_placeholder.success("✅ Answer generated successfully!")

    # Debug info
    with st.expander("🧪 Debug: Rewritten Query & Retrieval"):
        st.write("**Rewritten (standalone) query:**")
        st.code(standalone_q or "(empty)", language="text")
        st.write(f"**Retrieved {len(docs)} chunk(s).**")
