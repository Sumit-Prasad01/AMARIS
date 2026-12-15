from pathlib import Path

# Config paths
CONFIG_FILE_PATH = Path("config/config.yaml")
PARAMS_FILE_PATH = Path("params.yaml")

# api/routes.py
BASE_DIR            = "artifacts/data"
MAX_MB              = 50
MAX_FILES_PER_CHAT  = 20
MAX_USER_STORAGE_MB = 250
MAX_PDF_PAGES       = 300
WORKER_CONCURRENCY  = 1
JOB_STALE_SECONDS   = 180
JOB_HEARTBEAT_SEC   = 15
LLM_OPTIONS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "llama3-70b-8192",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b"
]

# frontend/app.py
POLL_INTERVAL = 2.0
MAX_POLLS = 120

# core/qa_system.py
RAG_TIMEOUT = 30
WEB_TIMEOUT = 10
MIN_ANSWER  = 30


# agents/parsing_agent.py
MIN_CHARS = 40

# rag/pdf_parser.py
MIN_PAGE_CHARS  = 30
MIN_CHUNK_CHARS = 50

# rag/vector_store.py
COLLECTION_NAME  = "research_papers"
EMBED_BATCH_SIZE = 64
VECTOR_DIM       = 384          # all-MiniLM-L6-v2 output dim
HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # or BAAI/bge-large-en-v1.5
# HF_MODEL_NAME = "BAAI/bge-base-en-v1.5"
# VECTOR_DIM    = 768

# rag_retriver.py
DENSE_FETCH_K  = 20          # over-fetch before rerank
BM25_FETCH_K   = 20
FINAL_TOP_K    = 5           # returned to QA system
RRF_K          = 60          # RRF constant (higher = smoother rank blending)

# rag/reranker.py
MODEL_NAME  = "BAAI/bge-reranker-base"
BATCH_SIZE  = 32

# rag/pdf_parser.py
CHUNK_OVERLAP = 200
CHUNK_SIZE = 1000


# services/auth_service.py
ALGORITHM     = "HS256"
ACCESS_TTL    = 30              # minutes — short-lived access token
REFRESH_TTL   = 60 * 24 * 7     # minutes — 7 days
SESSION_TTL   = 60 * 15         # seconds — 15 min single-use UI restore sid
MIN_PASSWORD_LEN = 10
LOGIN_FAIL_LIMIT = 5
LOGIN_LOCKOUT_SECONDS = 900

# services/chat_service.py
MAX_HISTORY = 6
MAX_Q_CHARS = 800

# services/redis_service.py
MAX_MEMORY_MSGS = 10          # messages kept hot in Redis per chat
MSG_TTL         = 60 * 60 * 24  # 24 h — evict idle chats automatically

# tools/web_search.py
CACHE_TTL        = 300        # seconds — same query reused for 5 min
CB_FAIL_LIMIT    = 3          # failures before circuit opens
CB_RESET_TIMEOUT = 60         # seconds before circuit half-opens
MIN_RESULT_CHARS = 50
TAVILY_MAX_RESULTS = 3
