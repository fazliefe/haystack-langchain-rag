"""
AOF-Haystack — İnteraktif CLI Arayüzü

Terminal'de soru-cevap döngüsü sunar.
İlk çalışmada belgeleri otomatik ingest eder.
"""
import sys
import argparse

# Windows terminali için UTF-8 desteği
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

from haystack.document_stores.in_memory import InMemoryDocumentStore

from src import config
from ingest import run_ingestion
from src.rag_pipeline import build_rag_pipeline, query_rag


def print_banner():
    print(r"""
    ╔══════════════════════════════════════════════════════╗
    ║       📚  AOF-Haystack RAG Sistemi  📚              ║
    ║       Açık Öğretim Ders Kitabı Asistanı             ║
    ╚══════════════════════════════════════════════════════╝
    """)


def print_answer(result: dict):
    """RAG pipeline sonucunu formatlı olarak yazdırır."""
    # Cevap
    llm_output = result.get("llm", {})
    replies = llm_output.get("replies", [])
    answer = replies[0] if replies else "Cevap üretilemedi."

    # Kaynaklar
    retriever_output = result.get("retriever", {})
    retrieved_docs = retriever_output.get("documents", [])

    print(f"\n{'─'*60}")
    print(f"💬 Cevap:\n")
    print(answer)

    if retrieved_docs:
        print(f"\n📄 Kaynaklar ({len(retrieved_docs)} doküman):")
        seen_sources = set()
        for doc in retrieved_docs:
            source = doc.meta.get("source", doc.meta.get("file_path", "Bilinmiyor"))
            # Sadece dosya adını göster
            if "/" in str(source) or "\\" in str(source):
                source = str(source).replace("\\", "/").split("/")[-1]
            if source not in seen_sources:
                seen_sources.add(source)
                score = doc.score if hasattr(doc, "score") and doc.score else "N/A"
                print(f"   • {source} (skor: {score})")

    print(f"{'─'*60}\n")


def main():
    parser = argparse.ArgumentParser(description="AOF-Haystack RAG Sistemi")
    parser.add_argument(
        "--no-tracing", action="store_true",
        help="Langfuse tracing devre dışı"
    )
    args = parser.parse_args()

    print_banner()

    # 1) Belgeleri yükle
    print("📚 Belgeler yükleniyor ve işleniyor...")
    print("   (Bu işlem ilk seferde birkaç dakika sürebilir)\n")

    document_store = run_ingestion()

    if document_store.count_documents() == 0:
        print("❌ Hiç doküman bulunamadı. raw/ klasöründe PDF olduğundan emin olun.")
        sys.exit(1)

    enable_tracing = not args.no_tracing

    # 2) RAG Pipeline oluştur
    print(f"🔧 Groq RAG pipeline oluşturuluyor (model: {config.GROQ_MODEL})...")
    pipeline = build_rag_pipeline(document_store, enable_tracing=enable_tracing)


    print("✅ Sistem hazır!\n")

    # 3) Soru-Cevap döngüsü
    print(f"[Groq API] Bir soru sorun (çıkmak için 'q' veya 'çık' yazın):\n")

    while True:
        try:
            query = input("🔹 Soru: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Güle güle!")
            break

        if not query:
            continue

        if query.lower() in ("q", "quit", "exit", "çık", "çıkış"):
            print("👋 Güle güle!")
            break

        try:
            result = query_rag(pipeline, query)
            print_answer(result)
        except Exception as e:
            print(f"\n❌ Hata: {e}\n")


if __name__ == "__main__":
    main()
