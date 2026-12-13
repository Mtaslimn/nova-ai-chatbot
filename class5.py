import os
import json
import bcrypt
import uuid
from pathlib import Path
from datetime import datetime, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi import UploadFile, File
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from jose import jwt, JWTError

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

SECRET_KEY  = "nova-secret-key-change-in-production"
ALGORITHM   = "HS256"
COOKIE_NAME = "nova_token"

HISTORY_FILE  = "chat_history.json"
USERS_FILE    = "users.json"
FEEDBACK_FILE = "feedback.json"

# ── Password hashing (direct bcrypt — no passlib) ─────────
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password[:72].encode(), bcrypt.gensalt()).decode()

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain[:72].encode(), hashed.encode())

# ── JWT helpers ───────────────────────────────────────────
def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "exp": datetime.utcnow() + timedelta(hours=24)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def decode_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None

# ── Auth helper ───────────────────────────────────────────
def get_current_user(request: Request):
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    return decode_token(token)

# ── User storage ──────────────────────────────────────────
def load_users() -> dict:
    if Path(USERS_FILE).exists():
        try:
            with open(USERS_FILE, "r") as f:
                content = f.read().strip()
                if not content:
                    return {}
                return json.loads(content)
        except json.JSONDecodeError:
            return {}
    return {}

def save_users(users: dict):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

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

    history[username].append({
        "user": user_msg,
        "bot": bot_reply,
        "timestamp": datetime.now().isoformat()
    })

    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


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
app.mount("/static", StaticFiles(directory="static"), name="static")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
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
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", status_code=302)
    users = load_users()
    email = users.get(user, {}).get("email", "")
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={
            "request": request,
            "username": user,
            "email": email
        }
    )

@app.get("/pricing", response_class=HTMLResponse)
def pricing(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="pricing.html",
        context={"request": request}
    )

# ── Login ─────────────────────────────────────────────────
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if get_current_user(request):
        return RedirectResponse("/home", status_code=302)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={}
    )

@app.post("/login")
async def login(request: Request):
    body     = await request.json()
    username = body.get("username", "").strip()
    password = body.get("password", "")

    users = load_users()
    if username not in users:
        return JSONResponse({"error": "User not found"}, status_code=401)
    if not verify_password(password, users[username]["password"]):
        return JSONResponse({"error": "Incorrect password"}, status_code=401)

    token    = create_token(username)
    response = JSONResponse({"message": "Login successful"})
    response.set_cookie(key=COOKIE_NAME, value=token, httponly=True, max_age=86400, samesite="lax")
    return response

# ── Register ──────────────────────────────────────────────
@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    if get_current_user(request):
        return RedirectResponse("/home", status_code=302)
    return templates.TemplateResponse(request = request, name="register.html", context={})

@app.post("/register")
async def register(request: Request):
    body     = await request.json()
    username = body.get("username", "").strip()
    password = body.get("password", "")
    email    = body.get("email", "").strip()

    if not username or not password or not email:
        return JSONResponse({"error": "All fields are required"}, status_code=400)
    if len(password) < 6:
        return JSONResponse({"error": "Password must be at least 6 characters"}, status_code=400)

    users = load_users()
    if username in users:
        return JSONResponse({"error": "Username already taken"}, status_code=400)
    for u in users.values():
        if u["email"] == email:
            return JSONResponse({"error": "Email already registered"}, status_code=400)

    users[username] = {"email": email, "password": hash_password(password)}
    save_users(users)

    token    = create_token(username)
    response = JSONResponse({"message": "Account created"})
    response.set_cookie(key=COOKIE_NAME, value=token, httponly=True, max_age=86400, samesite="lax")
    return response

# ── Logout ────────────────────────────────────────────────
@app.get("/logout")
def logout():
    response = RedirectResponse("/login", status_code=302)
    response.delete_cookie(COOKIE_NAME)
    return response

# ── Me endpoint — for frontend to get user info ───────────
@app.get("/me")
def me(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)
    users = load_users()
    email = users.get(user, {}).get("email", "")
    return JSONResponse({"username": user, "email": email})

# ══════════════════════════════════════════════════════════
# PROTECTED ROUTES
# ══════════════════════════════════════════════════════════

@app.get("/chatbot", response_class=HTMLResponse)
def chatbot_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", status_code=302)
    return templates.TemplateResponse(request = request, name = "chatbox.html", context = {"request" : request, "username": user})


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

    # STEP 1: Build RAG or general LLM prompt
    prompt, used_rag, sources = build_rag_prompt(
        data.message,
        username=user
    )

    # STEP 2: First LLM request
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
{data.message}

Answer:
"""

        # STEP 5: Make second LLM request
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

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            {"error": "Only PDF files are allowed"},
            status_code=400
        )

    pdf_bytes = await file.read()

    if not pdf_bytes:
        return JSONResponse(
            {"error": "Empty PDF file"},
            status_code=400
        )

    if len(pdf_bytes) > 10 * 1024 * 1024:
        return JSONResponse(
            {"error": "PDF must be smaller than 10 MB"},
            status_code=413
        )

    try:
        chunks = process_pdf(pdf_bytes, file.filename)

        document_id = uuid.uuid4().hex

        add_pdf_chunks(
            user,
            document_id,
            chunks
        )

        return JSONResponse({
            "message": "PDF uploaded successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_chunks": len(chunks)
        })

    except ValueError as error:
        return JSONResponse(
            {"error": str(error)},
            status_code=400
        )

@app.get("/pdf/list")
def list_pdfs(request: Request):

    user = get_current_user(request)

    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    results = pdf_collection.get(
        where={"username": user},
        include=["metadatas"]
    )

    documents = {}

    for metadata in results.get("metadatas", []):

        document_id = metadata["document_id"]

        documents[document_id] = {
            "document_id": document_id,
            "filename": metadata["source"]
        }

    return JSONResponse({
        "documents": list(documents.values())
    })

@app.delete("/pdf/{document_id}")
def remove_pdf(document_id: str, request: Request):

    user = get_current_user(request)

    if not user:
        return JSONResponse(
            {"error": "Not authenticated"},
            status_code=401
        )

    deleted = delete_pdf_document(
        user,
        document_id
    )

    if not deleted:
        return JSONResponse(
            {"error": "PDF not found"},
            status_code=404
        )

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

    return JSONResponse(history.get(user, []))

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

    users  = load_users()
    colors = [
        "linear-gradient(135deg,#6c63ff,#8b5cf6)",
        "linear-gradient(135deg,#ff6b9d,#f97316)",
        "linear-gradient(135deg,#4ade80,#06b6d4)",
        "linear-gradient(135deg,#facc15,#f97316)",
    ]

    feedback = load_feedback()
    new_entry = {
        "username":  user,
        "role":      users.get(user, {}).get("email", "Nova User"),
        "rating":    int(rating),
        "text":      text,
        "avatar":    user[0].upper(),
        "color":     colors[len(feedback) % len(colors)],
        "timestamp": datetime.now().strftime("%Y-%m-%d")
    }
    feedback.append(new_entry)
    save_feedback(feedback)
    return JSONResponse({"message": "Feedback saved", "entry": new_entry})