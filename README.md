# Nova — AI Chatbot Web Application

> A full-stack AI-powered SaaS chatbot built with FastAPI, RAG, and JWT authentication.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## What is Nova?

Nova is a full-stack AI chatbot web application that combines **Retrieval Augmented Generation (RAG)** with a general-purpose language model. It answers questions from a custom knowledge base when relevant, and falls back to general AI responses for everything else.

---

## Features

- **Hybrid RAG Chatbot** — Uses ChromaDB to search your knowledge base first, falls back to LLM for general questions
- **JWT Authentication** — Secure login, register, and logout with HTTP-only cookies
- **User Dashboard** — Home page shows logged-in user info (username, email)
- **Chat History** — All conversations are saved and viewable on demand
- **Feedback System** — Users can submit star ratings and written feedback that persists and displays on the homepage
- **Protected Routes** — Unauthenticated users cannot access the chatbot or dashboard
- **Dark Glassmorphism UI** — Consistent dark theme across all pages

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| AI Model | OpenRouter API (Llama 3.3 70B) |
| RAG | ChromaDB + SentenceTransformers |
| Authentication | JWT (python-jose) + bcrypt |
| Storage | JSON files |

---

## Project Structure

```
BCT3/
├── class5.py              # Main FastAPI application
├── .env                   # API keys (not uploaded to GitHub)
├── requirements.txt       # Python dependencies
│
├── rag/
│   ├── chroma_store.py    # ChromaDB vector store setup
│   └── rag_pipeline.py    # Hybrid RAG prompt builder
│
├── data/
│   ├── faq.txt            # Knowledge base documents
│   └── notes.txt
│
├── templates/
│   ├── home.html          # Authenticated home dashboard
│   ├── chatbox.html       # Chatbot interface
│   ├── login.html         # Login page
│   ├── register.html      # Register page
│   └── pricing.html       # Pricing page
│
└── static/                # CSS, images, assets
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/nova-ai-chatbot.git
cd nova-ai-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create your `.env` file

Create a file named `.env` in the root folder:

```
OPENROUTER_API_KEY=your_api_key_here
LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free
```

Get your free API key at [openrouter.ai](https://openrouter.ai)

### 5. Run the server

```bash
uvicorn class5:app --reload
```

### 6. Open in browser

```
http://localhost:8000
```

---

## How It Works

### Authentication Flow
```
Register → Password hashed with bcrypt → Saved to users.json
Login    → Verify hash → Generate JWT → Set as HTTP-only cookie
Access   → Every protected route checks the cookie automatically
Logout   → Cookie deleted → Redirect to login
```

### RAG Pipeline
```
User Message
     ↓
Search ChromaDB for relevant documents
     ↓
Match found?  → YES → Answer using document context
              → NO  → Fallback to general LLM response
     ↓
Save to chat history
```

---

## Pages

| Route | Description | Auth Required |
|---|---|---|
| `/` | Redirects to login or home | No |
| `/login` | Login page | No |
| `/register` | Register page | No |
| `/home` | User dashboard | ✅ Yes |
| `/chatbot` | AI chat interface | ✅ Yes |
| `/pricing` | Pricing plans | No |
| `/logout` | Clears session | No |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/login` | Authenticate user |
| POST | `/register` | Create new account |
| GET | `/logout` | Clear session cookie |
| GET | `/me` | Get current user info |
| POST | `/chat` | Send message to AI |
| GET | `/history` | Get chat history |
| DELETE | `/history` | Clear chat history |
| GET | `/feedback` | Get all feedback |
| POST | `/feedback` | Submit new feedback |

---

## Environment Variables

| Variable | Description |
|---|---|
| `OPENROUTER_API_KEY` | Your OpenRouter API key |
| `LLM_MODEL` | Model to use (default: llama-3.3-70b-instruct:free) |

---

## Known Issues & Solutions

| Issue | Solution Applied |
|---|---|
| `bcrypt` incompatible with `passlib` | Switched to direct `import bcrypt` |
| RAG blocking general questions | Built hybrid fallback mode in `rag_pipeline.py` |
| Empty JSON file crashing server | Added `try/except` + empty content check |

---

## Future Improvements

- [ ] Replace JSON storage with SQLite or PostgreSQL
- [ ] Per-user chat history (currently shared)
- [ ] PDF/DOCX upload support for RAG knowledge base
- [ ] Email verification on registration
- [ ] Admin dashboard for managing users and feedback

---

## License

This project is licensed under the MIT License.

---

## Author

**MD. Taslim Khan**  
Built as part of a full-stack AI development project.