import os
import json
import re
import uuid
import time
import threading
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi import UploadFile, File
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from clerk_backend_api import AuthenticateRequestOptions, authenticate_request
from supabase import create_client

from rag.chroma_store import create_vector_store
from rag.rag_pipeline import build_rag_prompt
from rag.pdf_processor import process_pdf
from rag.chroma_store import (
    add_pdf_chunks,
    delete_pdf_document,
    pdf_collection
)

# ── Config ────────────────────────────────────────────────
load_dotenv()

CLERK_SECRET_KEY = os.getenv("CLERK_SECRET_KEY", "")
CLERK_JWT_KEY = os.getenv("CLERK_JWT_KEY", "").replace("\\n", "\n") or None
CLERK_PUBLISHABLE_KEY = os.getenv("CLERK_PUBLISHABLE_KEY", "")

def clerk_authorized_parties() -> list[str]:
    """Build Clerk's exact allowed browser origins, including Vercel deploy URLs."""
    configured = os.getenv("CLERK_AUTHORIZED_PARTIES")
    parties = [
        value.strip().rstrip("/")
        for value in (configured or "http://localhost:8000,http://127.0.0.1:8000").split(",")
        if value.strip()
    ]
    # Vercel provides hostnames without a scheme. Include both the deployment
    # hostname and the stable production hostname when they are available.
    for variable in ("VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        hostname = os.getenv(variable, "").strip().rstrip("/")
        if hostname:
            origin = hostname if "://" in hostname else f"https://{hostname}"
            if origin not in parties:
                parties.append(origin)
    return parties

CLERK_AUTHORIZED_PARTIES = clerk_authorized_parties()
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "") or os.getenv("SUPABASE_SECRET_KEY", "")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "pdf-files")

RUNTIME_DATA_DIR = Path("/tmp") if os.getenv("VERCEL") == "1" else Path(".")
HISTORY_FILE  = RUNTIME_DATA_DIR / "chat_history.json"
FEEDBACK_FILE = RUNTIME_DATA_DIR / "feedback.json"
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_BYTES", str(5 * 1024 * 1024)))
MAX_TOTAL_PDF_BYTES = int(os.getenv("MAX_TOTAL_PDF_BYTES", str(850 * 1024 * 1024)))
MAX_PDFS_PER_USER = int(os.getenv("MAX_PDFS_PER_USER", "2"))
MAX_CHAT_REQUESTS_PER_DAY = int(os.getenv("MAX_CHAT_REQUESTS_PER_DAY", "20"))
MAX_PDF_UPLOADS_PER_DAY = int(os.getenv("MAX_PDF_UPLOADS_PER_DAY", "3"))
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "1000"))
MAX_HISTORY_EXCHANGES = max(1, int(os.getenv("MAX_HISTORY_EXCHANGES", "5")))
MAX_HISTORY_REPLY_CHARS = max(500, int(os.getenv("MAX_HISTORY_REPLY_CHARS", "8000")))
QUOTA_FILE = RUNTIME_DATA_DIR / "usage.json"
_quota_lock = threading.Lock()
_request_times = {}
_supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY) if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY else None

def check_burst_limit(username: str, action: str, limit: int, window_seconds: int = 60) -> bool:
    now = time.monotonic()
    key = (username, action)
    with _quota_lock:
        recent = [stamp for stamp in _request_times.get(key, []) if now - stamp < window_seconds]
        if len(recent) >= limit:
            _request_times[key] = recent
            return False
        recent.append(now)
        _request_times[key] = recent
        return True

def check_quota(username: str, action: str, limit: int) -> bool:
    """Atomically consume a small daily per-user allowance."""
    today = datetime.now().date().isoformat()
    with _quota_lock:
        try:
            data = json.loads(Path(QUOTA_FILE).read_text(encoding="utf-8")) if Path(QUOTA_FILE).exists() else {}
        except (json.JSONDecodeError, OSError):
            data = {}
        entry = data.get(username, {})
        if entry.get("date") != today:
            entry = {"date": today}
        if entry.get(action, 0) >= limit:
            return False
        entry[action] = entry.get(action, 0) + 1
        data[username] = entry
        Path(QUOTA_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")
        return True

def reserve_pdf_storage(username: str, document_id: str, size_bytes: int) -> bool:
    """Keep a global single-process cap below the Supabase free storage allowance."""
    with _quota_lock:
        try:
            data = json.loads(Path(QUOTA_FILE).read_text(encoding="utf-8")) if Path(QUOTA_FILE).exists() else {}
        except (json.JSONDecodeError, OSError):
            data = {}
        stored = data.get("_pdf_storage", {})
        if sum(stored.values()) + size_bytes > MAX_TOTAL_PDF_BYTES:
            return False
        stored[f"{username}:{document_id}"] = size_bytes
        data["_pdf_storage"] = stored
        Path(QUOTA_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")
        return True

def release_pdf_storage(username: str, document_id: str):
    with _quota_lock:
        try:
            data = json.loads(Path(QUOTA_FILE).read_text(encoding="utf-8")) if Path(QUOTA_FILE).exists() else {}
        except (json.JSONDecodeError, OSError):
            data = {}
        stored = data.get("_pdf_storage", {})
        stored.pop(f"{username}:{document_id}", None)
        data["_pdf_storage"] = stored
        Path(QUOTA_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")

def user_pdf_objects(username: str) -> dict:
    if _supabase is None:
        return {}
    stored = _supabase.storage.from_(SUPABASE_BUCKET).list(username, {"limit": MAX_PDFS_PER_USER + 1})
    return {
        item.get("name", "").split("--", 1)[0]: item.get("name", "")
        for item in stored if item.get("name", "")
    }

def user_pdf_documents(username: str) -> dict:
    objects = user_pdf_objects(username)
    indexed = pdf_collection.get(where={"username": username}, include=["metadatas"])
    names = {metadata.get("document_id", ""): metadata.get("source", "") for metadata in indexed.get("metadatas", []) if metadata}
    documents = {}
    for document_id, object_name in objects.items():
        stored_filename = object_name.split("--", 1)[1] if "--" in object_name else object_name
        documents[document_id] = names.get(document_id) or stored_filename
    return documents

def restore_user_pdf_index(username: str):
    """Rebuild missing local Chroma entries from the user's private object storage."""
    if _supabase is None:
        raise RuntimeError("PDF storage is not configured")
    stored = user_pdf_objects(username)
    indexed = pdf_collection.get(where={"username": username}, include=["metadatas"])
    indexed_ids = {metadata.get("document_id") for metadata in indexed.get("metadatas", []) if metadata}
    for document_id, object_name in stored.items():
        if not document_id or document_id in indexed_ids:
            continue
        pdf_bytes = _supabase.storage.from_(SUPABASE_BUCKET).download(f"{username}/{object_name}")
        source_name = object_name.split("--", 1)[1] if "--" in object_name else object_name
        chunks = process_pdf(pdf_bytes, source_name)
        add_pdf_chunks(username, document_id, chunks)

# ── Clerk authentication ──────────────────────────────────
# ── Auth helper ───────────────────────────────────────────
def get_current_user(request: Request):
    if not CLERK_SECRET_KEY:
        return None
    try:
        state = authenticate_request(
            request,
            AuthenticateRequestOptions(
                secret_key=CLERK_SECRET_KEY,
                jwt_key=CLERK_JWT_KEY,
                authorized_parties=CLERK_AUTHORIZED_PARTIES,
                accepts_token=["session_token"],
            ),
        )
        if state.is_signed_in:
            return state.payload.get("sub")
        reason = getattr(state, "reason", None)
        if reason:
            print(f"Clerk rejected request authentication: {getattr(reason, 'name', str(reason))}")
    except Exception:
        return None
    return None

# ── User storage ──────────────────────────────────────────
# ── Chat history ──────────────────────────────────────────
def load_history() -> dict:

    if Path(HISTORY_FILE).exists():
        try:
            with open(HISTORY_FILE, "r") as f:
                content = f.read().strip()

                if not content:
                    return {}

                data = json.loads(content)

                # ✅ Auto-fix OLD history format (list → dict)
                if isinstance(data, list):
                    return {}

                return data

        except json.JSONDecodeError:
            return {}

    return {}

def save_to_history(username: str, user_msg: str, bot_reply: str):

    history = load_history()

    # create user history if not exists
    if username not in history:
        history[username] = []

    saved_reply = bot_reply
    if len(saved_reply) > MAX_HISTORY_REPLY_CHARS:
        saved_reply = saved_reply[:MAX_HISTORY_REPLY_CHARS].rstrip() + "\n\n[Reply shortened in saved history.]"

    history[username].append({
        "user": user_msg,
        "bot": saved_reply,
        "timestamp": datetime.now().isoformat()
    })
    history[username] = history[username][-MAX_HISTORY_EXCHANGES:]

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def default_feedback() -> list:
    return [
        {
            "username": "Anika Sharma",
            "role": "Product Manager",
            "rating": 5,
            "text": "Nova helped me write my entire product launch email sequence in 20 minutes. The quality was incredible — felt very human.",
            "avatar": "A",
            "color": "linear-gradient(135deg,#6c63ff,#8b5cf6)",
            "timestamp": "2026-01-10"
        },
        {
            "username": "Rohan Das",
            "role": "Full-Stack Developer",
            "rating": 5,
            "text": "As a developer, I use Nova to rubber-duck debug every single day. It's like having a senior engineer available 24/7.",
            "avatar": "R",
            "color": "linear-gradient(135deg,#ff6b9d,#f97316)",
            "timestamp": "2026-01-15"
        },
        {
            "username": "Maria Lopes",
            "role": "UX Designer",
            "rating": 5,
            "text": "I was skeptical about AI tools, but Nova genuinely surprised me. The responses are thoughtful, not generic. Highly recommend.",
            "avatar": "M",
            "color": "linear-gradient(135deg,#4ade80,#06b6d4)",
            "timestamp": "2026-01-20"
        }
    ]

# ── Feedback storage ──────────────────────────────────────

def load_feedback() -> list:
    if Path(FEEDBACK_FILE).exists():
        try:
            with open(FEEDBACK_FILE, "r") as f:
                content = f.read().strip()
                if not content:          # empty file → use defaults
                    return default_feedback()
                return json.loads(content)
        except json.JSONDecodeError:
            return default_feedback()
    return default_feedback()            # file doesn't exist → use defaults

def save_feedback(feedback: list):
    with open(FEEDBACK_FILE, "w") as f:
        json.dump(feedback, f, indent=2)

# ── App setup ─────────────────────────────────────────────
app = FastAPI()
create_vector_store()

templates = Jinja2Templates(directory="templates")
if Path("static").is_dir():
    app.mount("/static", StaticFiles(directory="static"), name="static")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or "not-configured",
    timeout=45.0,
    max_retries=0
)

LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# ══════════════════════════════════════════════════════════
# PUBLIC ROUTES
# ══════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    user = get_current_user(request)
    if user:
        return RedirectResponse("/home", status_code=302)
    return RedirectResponse("/login", status_code=302)

@app.get("/home", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="workspace.html",
        context={
            "request": request,
            "username": "Nova user",
            "email": "",
            "clerk_publishable_key": CLERK_PUBLISHABLE_KEY
        }
    )

@app.get("/pricing", response_class=HTMLResponse)
def pricing(request: Request):
    return RedirectResponse("/home", status_code=302)

# ── Login ─────────────────────────────────────────────────
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if get_current_user(request):
        return RedirectResponse("/home", status_code=302)
    return templates.TemplateResponse(
        request=request,
        name="auth.html",
        context={"clerk_publishable_key": CLERK_PUBLISHABLE_KEY}
    )

# ── Register ──────────────────────────────────────────────
@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return RedirectResponse("/login", status_code=302)

# ── Logout ────────────────────────────────────────────────
@app.get("/logout", response_class=HTMLResponse)
def logout_page(request: Request):
    return templates.TemplateResponse(request=request, name="logout.html", context={"clerk_publishable_key": CLERK_PUBLISHABLE_KEY})

# ── Me endpoint — for frontend to get user info ───────────
@app.get("/me")
def me(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)
    return JSONResponse({"user_id": user})

# ══════════════════════════════════════════════════════════
# PROTECTED ROUTES
# ══════════════════════════════════════════════════════════

@app.get("/chatbot", response_class=HTMLResponse)
def chatbot_page(request: Request):
    return templates.TemplateResponse(request=request, name="chatbox.html", context={"request": request, "username": "Nova user", "clerk_publishable_key": CLERK_PUBLISHABLE_KEY})


class ChatRequest(BaseModel):
    message: str



@app.post("/chat")
def chat_api(data: ChatRequest, request: Request):

    user = get_current_user(request)
    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    message = data.message.strip()
    if not message or len(message) > MAX_MESSAGE_CHARS:
        return JSONResponse({"error": f"Message must be between 1 and {MAX_MESSAGE_CHARS} characters."}, status_code=400)
    if not os.getenv("OPENROUTER_API_KEY"):
        return JSONResponse({"error": "AI service is not configured. Set OPENROUTER_API_KEY."}, status_code=503)
    if not check_burst_limit(user, "chat", 5):
        return JSONResponse({"error": "Please wait a minute before sending more questions."}, status_code=429)
    if not check_quota(user, "chat", MAX_CHAT_REQUESTS_PER_DAY):
        return JSONResponse({"error": "Daily chat limit reached. Please try again tomorrow."}, status_code=429)

    # STEP 1: Build RAG or general LLM prompt
    try:
        restore_user_pdf_index(user)
        prompt, used_rag, sources = build_rag_prompt(message, username=user)
    except Exception:
        return JSONResponse({"error": "Could not load your documents. Please try again shortly."}, status_code=503)

    # STEP 2: First LLM request
    if not check_quota(user, "provider_calls", MAX_CHAT_REQUESTS_PER_DAY):
        return JSONResponse({"error": "Daily AI usage limit reached. Please try again tomorrow."}, status_code=429)
    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    reply = completion.choices[0].message.content or ""

    # STEP 3: Check whether document context is insufficient
    if used_rag and "DOCUMENT_CONTEXT_INSUFFICIENT" in reply.strip():

        print("⚠️ Document context insufficient. Switching to general AI.")

        # STEP 4: Create general AI prompt
        fallback_prompt = f"""
You are Nova AI, a helpful and intelligent AI assistant.

The uploaded documents do not contain enough information
to answer the user's question.

Answer the question using your general knowledge.

Rules:
- Give a clear and accurate answer.
- Be helpful and conversational.
- Do not claim that your answer came from uploaded documents.
- If you are unsure, say so.

User Question:
{message}

Answer:
"""

        # STEP 5: Make second LLM request
        if not check_quota(user, "provider_calls", MAX_CHAT_REQUESTS_PER_DAY):
            reply = "Your document did not contain enough information, and today's AI usage limit has been reached. Please try again tomorrow."
            used_rag = False
            sources = []
        else:
            fallback_completion = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "user", "content": fallback_prompt}
                ]
            )

            reply = fallback_completion.choices[0].message.content or ""

            # STEP 6: Update response source
            used_rag = False
            sources = []

        print("✅ General AI fallback completed.")

    # STEP 7: Save final answer in chat history
    save_to_history(user, data.message, reply)

    # STEP 8: Return response to frontend
    return JSONResponse({
        "reply": reply,
        "rag_used": used_rag,
        "sources": sources
    })


@app.post("/pdf/upload")
async def upload_pdf(
    request: Request,
    file: UploadFile = File(...)
):
    user = get_current_user(request)

    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    if _supabase is None:
        return JSONResponse({"error": "PDF storage is not configured. Add the Supabase storage settings."}, status_code=503)

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            {"error": "Only PDF files are allowed"},
            status_code=400
        )

    if len(user_pdf_documents(user)) >= MAX_PDFS_PER_USER:
        return JSONResponse({"error": f"You can store up to {MAX_PDFS_PER_USER} PDFs. Delete one before uploading another."}, status_code=429)

    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)

    if not pdf_bytes:
        return JSONResponse(
            {"error": "Empty PDF file"},
            status_code=400
        )

    if len(pdf_bytes) > MAX_PDF_BYTES:
        return JSONResponse(
            {"error": f"PDF must be no larger than {MAX_PDF_BYTES // (1024 * 1024)} MB"},
            status_code=413
        )

    if not check_burst_limit(user, "uploads", 2):
        return JSONResponse({"error": "Please wait a minute before uploading another PDF."}, status_code=429)
    if not check_quota(user, "uploads", MAX_PDF_UPLOADS_PER_DAY):
        return JSONResponse({"error": "Daily PDF upload limit reached. Please try again tomorrow."}, status_code=429)

    document_id = None
    storage_path = None
    storage_reserved = False
    try:
        chunks = process_pdf(pdf_bytes, file.filename)

        document_id = uuid.uuid4().hex
        if not reserve_pdf_storage(user, document_id, len(pdf_bytes)):
            return JSONResponse({"error": "The shared PDF storage limit has been reached. Please try again later."}, status_code=429)
        storage_reserved = True

        safe_filename = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
        if safe_filename.lower().endswith(".pdf"):
            safe_filename = safe_filename[:120]
        else:
            safe_filename = safe_filename[:116].rstrip("._-") + ".pdf"
        safe_filename = safe_filename or "document.pdf"
        object_name = f"{document_id}--{safe_filename}"
        storage_path = f"{user}/{object_name}"
        _supabase.storage.from_(SUPABASE_BUCKET).upload(
            storage_path,
            pdf_bytes,
            {"content-type": "application/pdf", "upsert": "false"},
        )
        add_pdf_chunks(user, document_id, chunks)

        return JSONResponse({
            "message": "PDF uploaded successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_chunks": len(chunks)
        })

    except ValueError as error:
        cleanup_ok = True
        if storage_reserved and storage_path:
            try:
                _supabase.storage.from_(SUPABASE_BUCKET).remove([storage_path])
            except Exception:
                cleanup_ok = False
        if document_id and storage_reserved and cleanup_ok:
            release_pdf_storage(user, document_id)
        return JSONResponse(
            {"error": str(error)},
            status_code=400
        )
    except Exception:
        cleanup_ok = True
        if storage_reserved and storage_path:
            try:
                _supabase.storage.from_(SUPABASE_BUCKET).remove([storage_path])
            except Exception:
                cleanup_ok = False
        if document_id and storage_reserved and cleanup_ok:
            release_pdf_storage(user, document_id)
        return JSONResponse({"error": "The PDF could not be stored or indexed. Please try again."}, status_code=502)

@app.get("/pdf/list")
def list_pdfs(request: Request):

    user = get_current_user(request)

    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    if _supabase is None:
        return JSONResponse({"error": "PDF storage is not configured."}, status_code=503)

    try:
        documents = user_pdf_documents(user)
    except Exception:
        return JSONResponse({"error": "Could not reach the configured Supabase bucket. Check the URL, service role key, and bucket name."}, status_code=502)

    return JSONResponse({
        "documents": [{"document_id": document_id, "filename": filename} for document_id, filename in documents.items()]
    })

@app.get("/storage/status")
def storage_status(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse({"error": "Clerk could not verify this browser session. Confirm the publishable and secret keys belong to the same Clerk instance, then sign in again."}, status_code=401)
    if _supabase is None:
        return JSONResponse({"connected": False, "message": "Supabase storage is not configured on the server."})
    try:
        # A bucket-scoped list call verifies the URL, credentials, bucket, and access.
        _supabase.storage.from_(SUPABASE_BUCKET).list(user, {"limit": 1})
        return JSONResponse({"connected": True, "message": "Connected to PDF storage."})
    except Exception:
        return JSONResponse({"connected": False, "message": "Supabase could not access this bucket. Check that it exists and the service role key is correct."}, status_code=502)

@app.delete("/pdf/{document_id}")
def remove_pdf(document_id: str, request: Request):

    user = get_current_user(request)

    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    if _supabase is None:
        return JSONResponse({"error": "PDF storage is not configured."}, status_code=503)

    if document_id not in user_pdf_documents(user):
        return JSONResponse({"error": "PDF not found"}, status_code=404)

    try:
        object_name = user_pdf_objects(user).get(document_id)
        if not object_name:
            return JSONResponse({"error": "PDF not found"}, status_code=404)
        _supabase.storage.from_(SUPABASE_BUCKET).remove([f"{user}/{object_name}"])
    except Exception:
        return JSONResponse({"error": "Could not remove the stored PDF."}, status_code=502)

    delete_pdf_document(user, document_id)

    release_pdf_storage(user, document_id)

    return JSONResponse({
        "message": "PDF deleted successfully"
    })


@app.get("/history")
def get_history(request: Request):

    user = get_current_user(request)
    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    history = load_history()

    recent = history.get(user, [])[-MAX_HISTORY_EXCHANGES:]
    if len(history.get(user, [])) > MAX_HISTORY_EXCHANGES:
        history[user] = recent
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    return JSONResponse(recent)

@app.delete("/history")
def clear_history(request: Request):

    user = get_current_user(request)
    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    history = load_history()
    history[user] = []

    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

    return JSONResponse({"message": "History cleared"})

# ── Feedback ──────────────────────────────────────────────
@app.get("/feedback")
def get_feedback():
    return JSONResponse(load_feedback())

@app.post("/feedback")
async def post_feedback(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    body   = await request.json()
    text   = body.get("text", "").strip()
    rating = body.get("rating", 5)

    if not text:
        return JSONResponse({"error": "Feedback text required"}, status_code=400)

    colors = [
        "linear-gradient(135deg,#6c63ff,#8b5cf6)",
        "linear-gradient(135deg,#ff6b9d,#f97316)",
        "linear-gradient(135deg,#4ade80,#06b6d4)",
        "linear-gradient(135deg,#facc15,#f97316)",
    ]

    feedback = load_feedback()
    new_entry = {
        "username":  user,
        "role":      "Nova User",
        "rating":    int(rating),
        "text":      text,
        "avatar":    user[0].upper(),
        "color":     colors[len(feedback) % len(colors)],
        "timestamp": datetime.now().strftime("%Y-%m-%d")
    }
    feedback.append(new_entry)
    save_feedback(feedback)
    return JSONResponse({"message": "Feedback saved", "entry": new_entry})
