# Nova AI

**Ask your PDFs. Get clear answers.**

Nova is an AI chat app that lets signed-in users upload PDFs, ask questions about their documents, and get answers grounded in document content. When the PDFs do not contain a useful answer, Nova can fall back to general AI.

**Live project:** _Add the deployed URL here after hosting._
**Source code:** [GitHub repository](https://github.com/Mtaslimn/nova-ai-chatbot)

## What it does

- **Clerk sign-in:** Users create an account and sign in through Clerk.
- **Private PDF storage:** Original PDF files are stored in a private Supabase Storage bucket, grouped by Clerk user ID.
- **Document search:** Nova extracts and chunks PDF text, creates embeddings, and searches the signed-in user's document chunks with ChromaDB.
- **Grounded answers:** Relevant document content is sent with the user's question to an OpenRouter model.
- **General AI fallback:** When the PDF context is insufficient, Nova answers using the configured model's general knowledge.
- **Recent history:** The app retains the latest five question-and-answer exchanges per user.

## How it works

```text
Sign in with Clerk
        ↓
Upload a PDF ──→ Store original in private Supabase bucket
        │
        └────────→ Extract text → Split into chunks → Embed → Save in ChromaDB

Ask Nova a question
        ↓
Verify Clerk session → Search that user's PDF chunks
        ↓
Build a document-grounded prompt → Ask OpenRouter
        ↓
Use general AI fallback if document context is insufficient
        ↓
Return the answer → Save the exchange in chat_history.json
```

## Technology

| Area | Technology |
|---|---|
| Web app and API | Python, FastAPI, Jinja2 |
| Browser UI | HTML, CSS, JavaScript |
| Authentication | Clerk Browser SDK and Clerk Backend SDK |
| Original PDF files | Supabase Storage |
| Text extraction | pypdf |
| Embeddings and vector search | ChromaDB's ONNX MiniLM model |
| AI responses | OpenRouter API |
| Local chat and usage data | JSON files |
| Hosting configuration | Render Blueprint |

## Run locally

### Requirements

- Python 3.10 or newer
- A Clerk application
- A Supabase project with a private Storage bucket
- An OpenRouter API key for AI responses

### Setup

```bash
git clone https://github.com/Mtaslimn/nova-ai-chatbot.git
cd nova-ai-chatbot
python -m venv .venv
```

Activate the virtual environment, then install packages:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the credentials. Keep `.env` private; it is ignored by Git.

```env
OPENROUTER_API_KEY=
LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free

CLERK_PUBLISHABLE_KEY=
CLERK_SECRET_KEY=
CLERK_JWT_KEY=
CLERK_AUTHORIZED_PARTIES=http://localhost:8000,http://127.0.0.1:8000

SUPABASE_URL=
SUPABASE_SECRET_KEY=
SUPABASE_BUCKET=pdf-files
```

For Supabase, use a server-only Secret key or the legacy service-role key. Never put it in browser code or commit it. The app also accepts `SUPABASE_SERVICE_ROLE_KEY` in place of `SUPABASE_SECRET_KEY`.

Start the server:

```bash
uvicorn class5:app --reload
```

Open [http://localhost:8000](http://localhost:8000).

## Limits and history

- Up to 2 PDFs per user
- 5 MiB and 100 pages per PDF
- 3 PDF uploads per day and 2 per minute
- 20 chat requests per day and 5 per minute
- 1,000 characters per user message
- 5 most recent question-and-answer exchanges per user
- Saved assistant replies are shortened at 8,000 characters

History is currently **per Clerk user**, not divided into named conversations. The five exchanges appear as one continuous recent transcript. Each new exchange removes the oldest one. The local `chat_history.json` file stores it; chat history is not stored in Supabase and is not sent to the AI model as conversation context.

Daily quota counts are stored in `usage.json`. ChromaDB stores vector data in `data/chroma_db`. These local files work for a single app process; they need persistent storage to survive hosting restarts. A multi-instance deployment should move history and quotas to a shared database and use a persistent/shared vector store.

## Deploy on Render

The repository includes a `render.yaml` Blueprint for a Render web service. Connect the GitHub repository to Render and create a Blueprint from it. Add the requested credentials as Render environment variables. Once Render assigns the service URL, set `CLERK_AUTHORIZED_PARTIES` to that exact HTTPS origin and allow the same origin in Clerk.

The included free Render service has an ephemeral filesystem. Chat history, daily quotas, and ChromaDB data can be lost on restarts or deploys; original PDFs in Supabase remain stored. Free Render services do not support persistent disks. Use a persistent database for history and quotas before relying on them in production. See [Render's free service limits](https://render.com/docs/free).

## Deploy on Vercel

The `pyproject.toml` declares the Python dependencies and configures Vercel to serve the FastAPI application exported as `app` from `class5.py`. ChromaDB's built-in ONNX embedding function provides the `all-MiniLM-L6-v2` model without the multi-gigabyte PyTorch dependency pulled in by Sentence Transformers. On Vercel, ChromaDB and local JSON state use `/tmp` because the deployed application directory is read-only. Add the credentials from `.env.example` as Vercel environment variables. The app automatically allows Vercel's `VERCEL_URL` and `VERCEL_PROJECT_PRODUCTION_URL` origins, but set `CLERK_AUTHORIZED_PARTIES` to include the exact HTTPS origin used by your custom domain (comma-separated if you have multiple domains). Add those same domains in Clerk's Authorized parties settings. After changing these settings, sign out and sign in again. `/tmp` is temporary and isolated to a function instance; ChromaDB indexes, chat history, and daily quotas may disappear on restarts or be unavailable to other instances. Original PDFs in Supabase remain stored.

## Project structure

```text
class5.py                  FastAPI routes and application logic
pyproject.toml             Vercel FastAPI entrypoint
rag/
  chroma_store.py          ChromaDB collections and PDF vector indexing
  pdf_processor.py         PDF text extraction and chunking
  rag_pipeline.py          Document retrieval and prompt construction
static/
  nova-clerk.js            Clerk browser initialization
templates/
  auth.html                Sign-in and sign-up page
  workspace.html           PDF workspace and upload UI
  chatbox.html             Nova chat UI
  clerk_bootstrap.html     Shared Clerk setup and authenticated fetch helper
  logout.html              Sign-out page
render.yaml                Render deployment Blueprint
requirements.txt           Python dependencies
.env.example               Environment variable template
```

## License

This project is licensed under the [MIT License](LICENSE).
