"""
AOF-Haystack — Langfuse Entegrasyonu

Haystack pipeline'larına Langfuse tracing callback'i ekler.
"""
import os
from langfuse import Langfuse

from src import config


def get_langfuse_client() -> Langfuse | None:
    """
    Langfuse istemcisini başlatır.
    API key'ler yoksa None döner.
    """
    if not config.LANGFUSE_PUBLIC_KEY or not config.LANGFUSE_SECRET_KEY:
        print("⚠️  Langfuse API key'leri tanımlı değil. Tracing devre dışı.")
        return None

    # Haystack-Langfuse entegrasyonu ortam değişkenlerini kullanır
    os.environ["LANGFUSE_PUBLIC_KEY"] = config.LANGFUSE_PUBLIC_KEY
    os.environ["LANGFUSE_SECRET_KEY"] = config.LANGFUSE_SECRET_KEY
    os.environ["LANGFUSE_HOST"] = config.LANGFUSE_HOST

    client = Langfuse(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
    )

    try:
        client.auth_check()
        print("✅ Langfuse bağlantısı başarılı!")
        return client
    except Exception as e:
        print(f"❌ Langfuse bağlantı hatası: {e}")
        return None


def get_langfuse_tracer():
    """
    Haystack pipeline'ında kullanmak için LangfuseConnector döner.
    langfuse-haystack paketi yüklü olmalı.
    """
    try:
        from haystack_integrations.components.connectors.langfuse import (
            LangfuseConnector,
        )
    except ImportError:
        print("⚠️  langfuse-haystack paketi bulunamadı. "
              "Yüklemek için: pip install langfuse-haystack")
        return None

    if not config.LANGFUSE_PUBLIC_KEY or not config.LANGFUSE_SECRET_KEY:
        print("⚠️  Langfuse API key'leri tanımlı değil. Tracing devre dışı.")
        return None

    # Ortam değişkenlerini ayarla (LangfuseConnector bunları kullanır)
    os.environ["LANGFUSE_PUBLIC_KEY"] = config.LANGFUSE_PUBLIC_KEY
    os.environ["LANGFUSE_SECRET_KEY"] = config.LANGFUSE_SECRET_KEY
    os.environ["LANGFUSE_HOST"] = config.LANGFUSE_HOST

    return LangfuseConnector(name="AOF-RAG")


def flush_langfuse(client: Langfuse | None):
    """Langfuse'daki bekleyen trace'leri gönderir."""
    if client:
        client.flush()
        print("📤 Langfuse trace'leri gönderildi.")
