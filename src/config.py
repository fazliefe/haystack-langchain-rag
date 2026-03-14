"""
AOF-Haystack RAG Sistemi — Merkezi Konfigürasyon
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Yollar ───────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "raw"

# ─── HuggingFace API ───────────────────────────────────────
HF_API_KEY = os.getenv("HF_API_KEY", "your_huggingface_api_key_here")

# ─── Embedding Modeli (HuggingFace Inference API) ─────────
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384  # paraphrase-multilingual-MiniLM-L12-v2 boyutu

# ─── Chunking Ayarları (Semantik Bölme) ───────────────────
# "sentence" kullanarak cümle sınırlarını koruruz, bu daha semantik bir bölme sağlar.
CHUNK_SPLIT_BY = "sentence"   # "word", "sentence", "passage"
CHUNK_SIZE = 10                # Cümle sayısı (her chunk'ta kaç cümle olsun)
CHUNK_OVERLAP = 2             # Cümle overlap'i (bağlamı korumak için)

# ─── Retrieval Ayarları ───────────────────────────────────
TOP_K = 5                     # retrieval'da kaç doküman dönsün

# ─── LLM Ayarları ─────────────────────────────────────────
LLM_PROVIDER = "groq"         # "groq" | "openai"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
GROQ_MODEL = "llama-3.3-70b-versatile"

# ─── LlamaCloud API ───────────────────────────────────────
LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY", "6dd39211-9a54-40ec-bbd6-05cb6de1ff2e")

# (SPQ Sıkıştırma Ayarları kaldırıldı)

# ─── Langfuse Ayarları ────────────────────────────────────
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "your_secret_key_here")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "your_public_key_here")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# ─── Prompt Ayarları ──────────────────────────────────────
# Prompt profilleri prompts.py dosyasında tanımlıdır
# Kullanılabilir profiller: default, detailed, concise, exam, code, comparison
PROMPT_PROFILE = "default"
