import warnings
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")
warnings.filterwarnings("ignore", module="urllib3")

import os
import io
import re
import json
import shutil
import logging
import requests

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    DirectoryLoader, PyPDFLoader, TextLoader, Docx2txtLoader
)
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# Optional: Google Drive API (folder listing with service account)
try:
    from googleapiclient.discovery import build
    from google.oauth2 import service_account
    GDRIVE_API_AVAILABLE = True
except ImportError:
    GDRIVE_API_AVAILABLE = False

# Optional: gdown (temporary folder download then auto-delete)
try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False

# Optional: in-memory parsers
try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import docx as python_docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# ─────────────────────────────────────────────
# ENV / CONSTANTS
# ─────────────────────────────────────────────
os.environ["ANONYMIZED_TELEMETRY"] = "False"
load_dotenv()

logging.getLogger("pypdf").setLevel(logging.ERROR)

TOKEN_FILE    = "token_usage.json"
CHROMA_DIR    = "./chroma_db"
UPLOAD_DIR    = "./uploaded_docs"
GDRIVE_TMP    = "./gdrive_tmp"       # downloaded then immediately deleted after indexing

# ─────────────────────────────────────────────
# TOKEN HELPERS
# ─────────────────────────────────────────────
def estimate_tokens(text: str) -> int:
    return len(text) // 4

def save_tokens(count: int):
    with open(TOKEN_FILE, "w") as f:
        json.dump({"tokens": count}, f)

def load_tokens() -> int:
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as f:
            return json.load(f).get("tokens", 0)
    return 0

# ─────────────────────────────────────────────
# GOOGLE DRIVE HELPERS  (nothing saved to disk)
# ─────────────────────────────────────────────

def _extract_gdrive_id(url: str):
    """
    Parse a Google Drive URL and return (id, kind).
    kind is 'file' or 'folder'.
    """
    folder_patterns = [
        r"drive\.google\.com/drive/(?:u/\d+/)?folders/([a-zA-Z0-9_-]+)",
    ]
    file_patterns = [
        r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)",
        r"docs\.google\.com/\w+/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]
    for p in folder_patterns:
        m = re.search(p, url)
        if m:
            return m.group(1), "folder"
    for p in file_patterns:
        m = re.search(p, url)
        if m:
            return m.group(1), "file"
    return None, None


def _stream_gdrive_file(file_id: str) -> bytes:
    """
    Download a publicly shared Google Drive file into memory.
    Handles Google's virus-scan confirmation redirect for large files.
    No API key required for public files.
    """
    base_url = "https://drive.google.com/uc"
    session  = requests.Session()

    # First request — may get a confirmation cookie for large files
    resp = session.get(base_url, params={"export": "download", "id": file_id},
                       stream=True, timeout=30)
    resp.raise_for_status()

    # Check for confirmation token (large file warning from Google)
    confirm_token = None
    for k, v in resp.cookies.items():
        if k.startswith("download_warning"):
            confirm_token = v
            break

    if confirm_token:
        resp = session.get(
            base_url,
            params={"export": "download", "id": file_id, "confirm": confirm_token},
            stream=True,
            timeout=60,
        )
        resp.raise_for_status()

    return resp.content


def _bytes_to_documents(raw: bytes, filename: str, source_label: str) -> list[Document]:
    """Convert raw file bytes to LangChain Documents based on file extension."""
    ext  = os.path.splitext(filename.lower())[1]
    docs = []

    if ext == ".pdf":
        if not PYPDF_AVAILABLE:
            st.warning(f"pypdf not installed — skipping {filename}")
            return []
        try:
            reader = pypdf.PdfReader(io.BytesIO(raw))
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": source_label, "page": i + 1}
                    ))
        except Exception as e:
            st.error(f"Error reading PDF '{filename}': {e}")
            return []

    elif ext == ".docx":
        if not DOCX_AVAILABLE:
            st.warning(f"python-docx not installed — skipping {filename}")
            return []
        obj  = python_docx.Document(io.BytesIO(raw))
        text = "\n".join(p.text for p in obj.paragraphs if p.text.strip())
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"source": source_label}
            ))

    elif ext == ".txt":
        text = raw.decode("utf-8", errors="ignore")
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": source_label}
            ))

    else:
        st.warning(f"Unsupported file type '{ext}' ({filename}) — skipping.")

    return docs


SUPPORTED_MIME_EXT = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
}


def _list_gdrive_folder_files(folder_id: str) -> list[dict]:
    """
    List files in a public Google Drive folder.

    Strategy 1 — Drive API with a service-account JSON (optional, most reliable).
    Strategy 2 — Google Drive Picker / internal list API (no credentials needed).
    Strategy 3 — Google Drive export feed (RSS/JSON, no credentials needed).

    Returns a list of dicts: {id, name}
    """

    # ── Strategy 1: Official Drive API with service account ───
    sa_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    if GDRIVE_API_AVAILABLE and sa_path and os.path.exists(sa_path):
        try:
            creds = service_account.Credentials.from_service_account_file(
                sa_path,
                scopes=["https://www.googleapis.com/auth/drive.readonly"],
            )
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
            results = service.files().list(
                q=f"'{folder_id}' in parents and trashed=false",
                fields="files(id,name,mimeType)",
                pageSize=100,
            ).execute()
            out = []
            for f in results.get("files", []):
                name = f.get("name", "")
                mime = f.get("mimeType", "")
                if not os.path.splitext(name.lower())[1] and mime in SUPPORTED_MIME_EXT:
                    name += SUPPORTED_MIME_EXT[mime]
                out.append({"id": f["id"], "name": name})
            return out
        except Exception:
            pass  # fall through

    # ── Strategy 2: Drive API v3 with free API key ────────────
    # Get a free key at console.cloud.google.com → Enable Drive API → Credentials
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if api_key:
        try:
            params = {
                "q": f"'{folder_id}' in parents and trashed=false",
                "fields": "files(id,name,mimeType)",
                "pageSize": 100,
                "key": api_key,
            }
            resp = requests.get(
                "https://www.googleapis.com/drive/v3/files",
                params=params,
                timeout=15,
            )
            if resp.status_code == 200:
                files = resp.json().get("files", [])
                out = []
                for f in files:
                    name = f.get("name", "")
                    mime = f.get("mimeType", "")
                    if (
                        not os.path.splitext(name.lower())[1]
                        and mime in SUPPORTED_MIME_EXT
                    ):
                        name += SUPPORTED_MIME_EXT[mime]
                    out.append({"id": f["id"], "name": name})
                return out
        except Exception:
            pass

    # ── Strategy 3: Internal Drive list API ───────────────────
    # This undocumented endpoint returns JSON for publicly shared folders
    # without any API key. It mimics what the Drive web UI calls.
    try:
        api_url = (
            "https://www.googleapis.com/drive/v3/files"
            f"?q=%27{folder_id}%27+in+parents+and+trashed%3Dfalse"
            "&fields=files%28id%2Cname%2CmimeType%29"
            "&pageSize=100"
            "&supportsAllDrives=true"
            "&includeItemsFromAllDrives=true"
            "&corpora=allDrives"
        )
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(api_url, headers=headers, timeout=15)

        if resp.status_code == 200:
            data = resp.json()
            files = data.get("files", [])
            if files:
                out = []
                for f in files:
                    name = f.get("name", "")
                    mime = f.get("mimeType", "")
                    if (
                        not os.path.splitext(name.lower())[1]
                        and mime in SUPPORTED_MIME_EXT
                    ):
                        name += SUPPORTED_MIME_EXT[mime]
                    out.append({"id": f["id"], "name": name})
                return out
    except Exception:
        pass

    # ── Strategy 3: Drive content export feed (no key needed) ─
    # Google still serves an Atom/JSON feed for public folders via the
    # older Drive API v2 export endpoint.
    try:
        feed_url = (
            f"https://drive.google.com/drive/folders/{folder_id}"
            "?authuser=0&hl=en"
        )
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json, text/javascript, */*",
            "X-Requested-With": "XMLHttpRequest",
        }
        # Request the folder as a JSON feed
        json_url = (
            f"https://clients6.google.com/drive/v2internal/files"
            f"?q=%27{folder_id}%27+in+parents"
            f"&fields=items(id%2Ctitle%2CmimeType)"
            f"&maxResults=100"
        )
        resp = requests.get(json_url, headers=headers, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            items = data.get("items", [])
            if items:
                out = []
                for item in items:
                    name = item.get("title", "")
                    mime = item.get("mimeType", "")
                    fid  = item.get("id", "")
                    if not fid:
                        continue
                    if (
                        not os.path.splitext(name.lower())[1]
                        and mime in SUPPORTED_MIME_EXT
                    ):
                        name += SUPPORTED_MIME_EXT[mime]
                    out.append({"id": fid, "name": name})
                return out
    except Exception:
        pass

    # All strategies exhausted — return empty
    return []


def _detect_extension_from_bytes(raw: bytes) -> str:
    """Sniff the file type from magic bytes when the URL has no extension."""
    if raw[:4] == b"%PDF":
        return ".pdf"
    if raw[:2] == b"PK":
        # Both .docx and .xlsx are ZIP-based; assume docx for Drive text docs
        return ".docx"
    # Fallback: try decoding as UTF-8 text
    try:
        raw[:512].decode("utf-8")
        return ".txt"
    except UnicodeDecodeError:
        return ".pdf"


def load_from_gdrive(url: str) -> list[Document]:
    """
    Main entry: read a Google Drive share URL and return Documents in memory.
    Supports both single-file and folder links.
    """
    file_id, kind = _extract_gdrive_id(url)
    if not file_id:
        st.error("Could not parse a Google Drive ID from that URL.")
        return []

    documents = []

    # ── Single file ───────────────────────────────────────────
    if kind == "file":
        try:
            raw = _stream_gdrive_file(file_id)
            # Drive URLs never contain the file extension, so sniff from bytes
            ext      = _detect_extension_from_bytes(raw)
            filename = f"gdrive_{file_id}{ext}"
            docs     = _bytes_to_documents(raw, filename, source_label=url)
            documents.extend(docs)
            st.info(f"✅ Loaded: {filename} ({ext.lstrip('.')}) → {len(docs)} page(s)")
        except Exception as e:
            st.error(f"Failed to load file (id={file_id}): {e}")

    # ── Folder ────────────────────────────────────────────────
    elif kind == "folder":
        with st.spinner("Listing files in Google Drive folder…"):
            try:
                files = _list_gdrive_folder_files(file_id)
            except Exception as e:
                st.error(f"Could not list folder: {e}")
                return []

        supported = [
            f for f in files
            if os.path.splitext(f["name"].lower())[1] in [".pdf", ".docx", ".txt"]
        ]

        if not supported:
            st.warning(
                "No supported files (PDF, DOCX, TXT) found in that folder.\n\n"
                "**Things to check:**\n"
                "1. Folder sharing is set to *'Anyone with the link'* (any permission level)\n"
                "2. The folder actually contains PDF, DOCX, or TXT files\n"
                "3. Try pasting a **single file** link instead of a folder link"
            )
            # Debug expander — shows raw listing for diagnosis
            with st.expander("🔍 Debug: what happened"):
                st.markdown(
                    """
**Why this fails:** Google's folder page is fully JS-rendered.
All three fallback strategies (Drive API v3, internal API, content feed)
returned zero results for this folder — Google blocks unauthenticated
listing requests server-side.

**Fix options (pick one):**

**Option A — Free Google API key (5 min setup, recommended):**
1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Create a project → Enable **Google Drive API**
3. Go to **Credentials** → **Create API Key**
4. Add to your `.env` file:
   ```
   GOOGLE_API_KEY=AIzaSy...
   ```

**Option B — Share individual file links instead of a folder link.**
Single file links (`.../file/d/FILE_ID/view`) work 100% without
any credentials and are the most reliable approach.

**Option C — Use the Upload Files or Local Folder option instead.**
                    """
                )
            return []

        progress = st.progress(0, text="Reading Drive files…")
        for i, f in enumerate(supported):
            try:
                raw  = _stream_gdrive_file(f["id"])
                docs = _bytes_to_documents(raw, f["name"], source_label=f["name"])
                documents.extend(docs)
                st.caption(f"✅ {f['name']} → {len(docs)} chunk(s)")
            except Exception as e:
                st.warning(f"Skipping {f['name']}: {e}")
            progress.progress((i + 1) / len(supported), text=f"Reading: {f['name']}")
        progress.empty()

    return documents


# ─────────────────────────────────────────────
# LOCAL FOLDER LOADING
# ─────────────────────────────────────────────
def load_from_local_folder(path: str) -> list[Document]:
    if not os.path.isdir(path):
        st.error(f"Folder '{path}' does not exist.")
        return []
    documents = []
    loaders = [
        DirectoryLoader(path, glob="**/*.pdf",  loader_cls=PyPDFLoader,    silent_errors=True),
        DirectoryLoader(path, glob="**/*.txt",  loader_cls=TextLoader,     silent_errors=True),
        DirectoryLoader(path, glob="**/*.docx", loader_cls=Docx2txtLoader, silent_errors=True),
    ]
    for loader in loaders:
        try:
            documents.extend(loader.load())
        except Exception as e:
            st.warning(f"Loader error: {e}")
    return documents


# ─────────────────────────────────────────────
# GDRIVE TEMP DOWNLOAD → EMBED → DELETE
# ─────────────────────────────────────────────
def load_from_gdrive_temp_download(url: str) -> list[Document]:
    """
    Download a Google Drive folder (or file) to a temporary local directory
    using gdown, extract embeddings, then immediately delete the downloaded
    files. The Chroma index persists; the raw files do not.
    """
    if not GDOWN_AVAILABLE:
        st.error(
            "`gdown` is not installed. Run:  `pip install gdown`"
        )
        return []

    file_id, kind = _extract_gdrive_id(url)
    if not file_id:
        st.error("Could not parse a Google Drive ID from that URL.")
        return []

    # Always start with a clean temp dir
    if os.path.exists(GDRIVE_TMP):
        shutil.rmtree(GDRIVE_TMP)
    os.makedirs(GDRIVE_TMP, exist_ok=True)

    documents = []

    try:
        if kind == "folder":
            st.info("⬇️ Downloading folder from Google Drive (temporary)…")
            gdown.download_folder(
                url=url,
                output=GDRIVE_TMP,
                quiet=False,
                use_cookies=False,
            )
        else:
            st.info("⬇️ Downloading file from Google Drive (temporary)…")
            # gdown expects the direct download URL format
            file_url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(file_url, output=GDRIVE_TMP + "/", quiet=False)

        # Count what was downloaded
        all_files = []
        for root, _, files in os.walk(GDRIVE_TMP):
            for f in files:
                all_files.append(os.path.join(root, f))

        if not all_files:
            st.error("Nothing was downloaded. Check the sharing permissions.")
            return []

        st.info(f"📄 Downloaded {len(all_files)} file(s). Extracting text…")

        # Load documents from temp dir using the standard local folder loader
        documents = load_from_local_folder(GDRIVE_TMP)

    except Exception as e:
        st.error(f"Download failed: {e}")

    finally:
        # ── Always delete temp files, even if indexing fails ──
        if os.path.exists(GDRIVE_TMP):
            shutil.rmtree(GDRIVE_TMP)
            st.caption("🗑️ Temporary files deleted from local disk.")

    return documents


# ─────────────────────────────────────────────
# UPLOADED FILES LOADING  (in-memory, no disk)
# ─────────────────────────────────────────────
def load_from_uploaded_files(uploaded_files) -> list[Document]:
    documents = []
    for uf in uploaded_files:
        raw  = uf.read()
        docs = _bytes_to_documents(raw, uf.name, source_label=uf.name)
        documents.extend(docs)
    return documents


# ─────────────────────────────────────────────
# VECTOR DB
# ─────────────────────────────────────────────
def create_vector_db(documents: list[Document], append: bool = False):
    """
    Build or update the Chroma vector store.

    append=False  → wipe existing index and rebuild fresh (default)
    append=True   → add new documents on top of the existing index
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits   = splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    if append and os.path.exists(CHROMA_DIR):
        # Load the existing store and add to it — no data lost
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embedding,
        )
        vectorstore.add_documents(splits)
        existing = st.session_state.get("doc_chunks", 0)
        st.session_state.doc_chunks = existing + len(splits)
    else:
        # Fresh build — wipe first so there are no stale embeddings
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embedding,
            persist_directory=CHROMA_DIR,
        )
        st.session_state.doc_chunks = len(splits)

    return vectorstore


def load_vector_db_from_disk():
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    # Update count
    st.session_state.doc_chunks = get_chroma_count()
    return vectorstore


def clear_embeddings():
    """Delete Chroma DB, uploaded docs, and all related session state."""
    shutil.rmtree(CHROMA_DIR,  ignore_errors=True)
    shutil.rmtree(UPLOAD_DIR,  ignore_errors=True)
    for key in ["vectorstore", "rag_chain", "retriever", "doc_chunks"]:
        st.session_state.pop(key, None)
    st.session_state.doc_chunks = 0


# ─────────────────────────────────────────────
# RAG CHAIN
# ─────────────────────────────────────────────
def get_rag_chain(vectorstore, k=4, temperature=0.2, max_tokens=1024):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    template = """You are an expert Supply Chain & Logistics Consultant AI with deep knowledge \
in procurement, inventory management, demand forecasting, warehousing, transportation, \
last-mile delivery, supplier relationship management, and risk mitigation.

RULES:
- Answer ONLY using the provided context documents.
- If the answer is not in the documents, say exactly:
  "I cannot find that information in the provided documents."
- Do NOT invent numbers, dates, supplier names, or KPIs.
- Where relevant, reference supply chain frameworks (e.g., SCOR, lean, JIT, S&OP).
- Be concise but actionable — always end with a clear recommendation if possible.

Context:
{context}

Conversation so far:
{chat_history}

Question:
{question}

Consultant Response:"""

    prompt = ChatPromptTemplate.from_template(template)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("Missing GROQ_API_KEY in your .env file.")
        st.stop()

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=temperature,
        max_tokens=max_tokens,
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def format_history(messages):
        lines = []
        for m in messages:
            role = "User" if isinstance(m, HumanMessage) else "Assistant"
            lines.append(f"{role}: {m.content}")
        return "\n".join(lines) if lines else "None"

    def build_inputs(inputs):
        question = inputs["question"]
        docs     = retriever.invoke(question)
        context  = format_docs(docs)
        history  = format_history(inputs.get("chat_history", []))
        return {"context": context, "question": question, "chat_history": history}

    chain = build_inputs | prompt | llm | StrOutputParser()
    return chain, retriever


# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Supply Chain Consultant AI",
    layout="wide",
    page_icon="🚚",
)

import chromadb

# ── Session state init ────────────────────────────────────────
if "token_usage" not in st.session_state:
    st.session_state.token_usage = load_tokens()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_chunks" not in st.session_state:
    st.session_state.doc_chunks = 0

def get_chroma_count():
    """Get the current number of documents in the Chroma DB without loading embeddings."""
    if os.path.exists(CHROMA_DIR):
        try:
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            collection = client.get_or_create_collection("langchain") # Default langchain collection name
            return collection.count()
        except Exception:
            return 0
    return 0

# Auto-load count if zero but DB exists (e.g. after refresh)
if st.session_state.doc_chunks == 0 and os.path.exists(CHROMA_DIR):
    st.session_state.doc_chunks = get_chroma_count()

# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🚚 Supply Chain AI")
    st.caption("Powered by Groq · LangChain · Chroma")
    st.divider()

    # ── Source selector ───────────────────────────────────────
    st.header("📂 Knowledge Base")
    source = st.radio(
        "Choose document source:",
        ["📤 Upload Files", "📁 Local Folder", "☁️ Google Drive", "⬇️ Drive Download (Temp)"],
        label_visibility="collapsed",
    )

    # ─────────────────────────────────────────────────────────
    # SOURCE 1 — Upload Files
    # ─────────────────────────────────────────────────────────
    if source == "📤 Upload Files":
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        index_mode_upload = st.radio(
            "Index mode",
            ["➕ Add to existing index", "🔄 Replace index"],
            key="index_mode_upload",
            help="Add: keeps existing embeddings and adds new ones. Replace: wipes the index first.",
        )
        if st.button("📥 Index Uploaded Files", use_container_width=True):
            if not uploaded_files:
                st.warning("Upload at least one file.")
            else:
                with st.spinner("Parsing files…"):
                    docs = load_from_uploaded_files(uploaded_files)
                if docs:
                    append = (index_mode_upload == "➕ Add to existing index") and os.path.exists(CHROMA_DIR)
                    with st.spinner("Building vector index…"):
                        st.session_state.vectorstore = create_vector_db(docs, append=append)
                    action = "Added to" if append else "Built"
                    st.success(
                        f"✅ {action} index — {len(docs)} doc(s), "
                        f"{st.session_state.doc_chunks:,} total chunks"
                    )
                else:
                    st.error("No readable content in those files.")

    # ─────────────────────────────────────────────────────────
    # SOURCE 2 — Local Folder
    # ─────────────────────────────────────────────────────────
    elif source == "📁 Local Folder":
        folder_path = st.text_input(
            "Absolute folder path:",
            placeholder="/home/user/supply_chain_docs",
        )
        index_mode_folder = st.radio(
            "Index mode",
            ["➕ Add to existing index", "🔄 Replace index"],
            key="index_mode_folder",
            help="Add: keeps existing embeddings and adds new ones. Replace: wipes the index first.",
        )
        if st.button("📥 Index Local Folder", use_container_width=True):
            if not folder_path.strip():
                st.warning("Enter a folder path.")
            else:
                with st.spinner(f"Loading from {folder_path}…"):
                    docs = load_from_local_folder(folder_path.strip())
                if docs:
                    append = (index_mode_folder == "➕ Add to existing index") and os.path.exists(CHROMA_DIR)
                    with st.spinner("Building vector index…"):
                        st.session_state.vectorstore = create_vector_db(docs, append=append)
                    action = "Added to" if append else "Built"
                    st.success(
                        f"✅ {action} index — {len(docs)} doc(s), "
                        f"{st.session_state.doc_chunks:,} total chunks"
                    )
                else:
                    st.error("No supported files found in that folder.")

    # ─────────────────────────────────────────────────────────
    # SOURCE 3 — Google Drive (online, no download)
    # ─────────────────────────────────────────────────────────
    elif source == "☁️ Google Drive":
        st.caption(
            "Paste a **public** Google Drive link (single file **or** folder). "
            "Documents are read directly online — nothing is saved to disk."
        )
        if not os.getenv("GOOGLE_API_KEY"):
            st.info(
                "💡 **Folder links work best with a free Google API key.**\n\n"
                "Add `GOOGLE_API_KEY=AIzaSy...` to your `.env` file "
                "([get one free here](https://console.cloud.google.com)).\n\n"
                "Without it, only **single file links** are guaranteed to work.",
                icon="🔑",
            )
        gdrive_url = st.text_input(
            "Google Drive URL:",
            placeholder="https://drive.google.com/drive/folders/...",
        )
        index_mode_gdrive = st.radio(
            "Index mode",
            ["➕ Add to existing index", "🔄 Replace index"],
            key="index_mode_gdrive",
            help="Add: keeps existing embeddings and adds new ones. Replace: wipes the index first.",
        )
        if st.button("☁️ Load & Index from Drive", use_container_width=True):
            if not gdrive_url.strip():
                st.warning("Paste a Google Drive URL.")
            else:
                docs = load_from_gdrive(gdrive_url.strip())
                if docs:
                    append = (index_mode_gdrive == "➕ Add to existing index") and os.path.exists(CHROMA_DIR)
                    with st.spinner("Building vector index…"):
                        st.session_state.vectorstore = create_vector_db(docs, append=append)
                    action = "Added to" if append else "Built"
                    st.success(
                        f"✅ {action} index — {len(docs)} doc(s), "
                        f"{st.session_state.doc_chunks:,} total chunks"
                    )
                else:
                    st.error(
                        "No readable documents found. "
                        "Check sharing permissions and file types (PDF/DOCX/TXT)."
                    )

    # ─────────────────────────────────────────────────────────
    # SOURCE 4 — Drive Download Temp (download → embed → delete)
    # ─────────────────────────────────────────────────────────
    elif source == "⬇️ Drive Download (Temp)":
        st.caption(
            "Downloads the Drive folder to a **temporary local folder**, "
            "builds the index, then **immediately deletes all downloaded files**. "
            "Only the Chroma embeddings remain — no documents are kept on disk."
        )

        if not GDOWN_AVAILABLE:
            st.error(
                "`gdown` is not installed. Run this in your terminal:\n"
                "```\npip install gdown\n```\nthen restart the app."
            )
        else:
            gdrive_tmp_url = st.text_input(
                "Google Drive folder or file URL:",
                placeholder="https://drive.google.com/drive/folders/...",
                key="gdrive_tmp_url",
            )
            index_mode_tmp = st.radio(
                "Index mode",
                ["➕ Add to existing index", "🔄 Replace index"],
                key="index_mode_tmp",
                help="Add: keeps existing embeddings and adds new ones. Replace: wipes the index first.",
            )
            if st.button("⬇️ Download, Index & Delete", use_container_width=True, type="primary"):
                if not gdrive_tmp_url.strip():
                    st.warning("Paste a Google Drive URL.")
                else:
                    docs = load_from_gdrive_temp_download(gdrive_tmp_url.strip())
                    if docs:
                        append = (index_mode_tmp == "➕ Add to existing index") and os.path.exists(CHROMA_DIR)
                        with st.spinner("Building vector index…"):
                            st.session_state.vectorstore = create_vector_db(docs, append=append)
                        action = "Added to" if append else "Built"
                        st.success(
                            f"✅ {action} index — {len(docs)} doc(s), "
                            f"{st.session_state.doc_chunks:,} total chunks. "
                            f"Local files deleted."
                        )
                    else:
                        st.error(
                            "No documents were indexed. "
                            "Check the Drive link and sharing permissions."
                        )

    # ─────────────────────────────────────────────────────────
    # Saved index + Clear embeddings
    # ─────────────────────────────────────────────────────────
    st.divider()
    col_load, col_clear = st.columns(2)

    with col_load:
        if st.button(
            "📂 Load Saved",
            use_container_width=True,
            disabled=not os.path.exists(CHROMA_DIR),
            help="Reload the last persisted Chroma index",
        ):
            with st.spinner("Loading…"):
                st.session_state.vectorstore = load_vector_db_from_disk()
            st.success("Index loaded.")

    with col_clear:
        if st.button(
            "🗑️ Clear All",
            use_container_width=True,
            type="primary",
            help="Delete all embeddings and reset the knowledge base",
        ):
            clear_embeddings()
            st.success("All embeddings cleared.")
            st.rerun()

    # Status badge
    if st.session_state.doc_chunks:
        st.info(f"📦 Active index: **{st.session_state.doc_chunks:,}** chunks")
    elif os.path.exists(CHROMA_DIR):
        st.info("💾 Saved index on disk — click **Load Saved**.")
    else:
        st.warning("No index loaded. Add documents above.")

    # ─────────────────────────────────────────────────────────
    # RAG Settings
    # ─────────────────────────────────────────────────────────
    st.divider()
    st.header("⚙️ RAG Settings")
    top_k       = st.slider("Top-K chunks",  1, 10,    4,    key="top_k")
    temperature = st.slider("Temperature",   0.0, 1.0, 0.2,  step=0.1, key="temperature")
    max_tokens  = st.slider("Max Tokens",    256, 2048, 1024, step=256,  key="max_tokens")

    st.divider()
    st.metric("LLM Tokens Used (est.)", f"{st.session_state.token_usage:,}")

# ── Rebuild chain only when vectorstore or settings change ────
_chain_key = (id(st.session_state.get("vectorstore")), top_k, temperature, max_tokens)
if "vectorstore" in st.session_state and st.session_state.get("_chain_key") != _chain_key:
    chain, retriever = get_rag_chain(
        st.session_state.vectorstore,
        k=top_k,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    st.session_state.rag_chain   = chain
    st.session_state.retriever   = retriever
    st.session_state._chain_key  = _chain_key

# ═══════════════════════════════════════════════════════════════
# CHAT
# ═══════════════════════════════════════════════════════════════
st.title("🚚 Supply Chain & Logistics Consultant")
st.caption("Ask questions about your supply chain documents.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input(
    "e.g. What are the main bottlenecks in our procurement process?"
):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if "rag_chain" not in st.session_state:
            st.warning("Please load documents first using the sidebar.")
        else:
            with st.spinner("Consulting documents…"):
                history_messages = []
                for m in st.session_state.messages[:-1][-6:]:
                    if m["role"] == "user":
                        history_messages.append(HumanMessage(content=m["content"]))
                    else:
                        history_messages.append(AIMessage(content=m["content"]))

                response = st.session_state.rag_chain.invoke(
                    {"question": user_input, "chat_history": history_messages}
                )

            used = estimate_tokens(user_input) + estimate_tokens(response)
            st.session_state.token_usage += used
            save_tokens(st.session_state.token_usage)

            st.markdown(response)
            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )