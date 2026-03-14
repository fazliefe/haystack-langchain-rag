"""
AOF-Haystack — Belge İşleme (Ingestion) Pipeline

raw/ klasöründeki PDF dosyalarını okur, chunk'lara böler,
embedding'ler ve InMemoryDocumentStore'a yazar.
"""
import sys
from pathlib import Path
from tqdm import tqdm

from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder, HuggingFaceAPIDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
import nltk

from src import config

import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# Cümle bazlı bölme için gerekli NLTK verisini indir
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception as e:
    print(f"⚠️ NLTK verisi indirilirken hata oluştu: {e}")


def create_document_store() -> InMemoryDocumentStore:
    """Yeni bir InMemoryDocumentStore oluşturur."""
    return InMemoryDocumentStore(
        embedding_similarity_function="cosine"
    )


def build_ingestion_pipeline(document_store: InMemoryDocumentStore) -> Pipeline:
    """
    PDF → Temizleme → Chunk'lama → Embedding (HF API) → Store yazma pipeline'ı.
    """
    pipeline = Pipeline()

    # 1) PDF → Document
    pipeline.add_component("converter", PyPDFToDocument())

    # 2) Temizleme
    pipeline.add_component("cleaner", DocumentCleaner(
        remove_empty_lines=True,
        remove_extra_whitespaces=True,
        remove_repeated_substrings=False,
    ))

    # 3) Chunk'lama
    pipeline.add_component("splitter", DocumentSplitter(
        split_by=config.CHUNK_SPLIT_BY,
        split_length=config.CHUNK_SIZE,
        split_overlap=config.CHUNK_OVERLAP,
    ))

    # 4) Embedding — HuggingFace Inference API (lokal model indirmez)
    pipeline.add_component("embedder", HuggingFaceAPIDocumentEmbedder(
        api_type="serverless_inference_api",
        api_params={"model": config.EMBEDDING_MODEL},
        token=Secret.from_token(config.HF_API_KEY),
    ))

    # 5) Store'a yazma
    pipeline.add_component("writer", DocumentWriter(
        document_store=document_store,
        policy=DuplicatePolicy.SKIP,
    ))

    # Bağlantılar
    pipeline.connect("converter", "cleaner")
    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "embedder")
    pipeline.connect("embedder", "writer")

    return pipeline


def get_pdf_files(pdf_dir: Path = None) -> list[Path]:
    """raw/ klasöründeki tüm PDF dosyalarını döndürür."""
    if pdf_dir is None:
        pdf_dir = config.RAW_PDF_DIR
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    return pdf_files


def run_ingestion(document_store: InMemoryDocumentStore = None,
                  pdf_dir: Path = None,
                  batch_size: int = 1) -> InMemoryDocumentStore:
    """
    Tüm PDF'leri işleyerek document store'a yazar. Daha önce yazıldıysa diskten okur.

    Args:
        document_store: Varolan bir store, yoksa yeni oluşturulur.
        pdf_dir: PDF dosyalarının klasörü.
        batch_size: Aynı anda kaç PDF işlenecek.

    Returns:
        Doldurulmuş InMemoryDocumentStore.
    """
    if document_store is None:
        document_store = create_document_store()

    store_path = config.BASE_DIR / "aof_document_store.json"

    # 1. Hazır veritabanı varsa yükle
    if store_path.exists():
        print(f"\n📂 Hazır veritabanı bulundu: {store_path.name}")
        print("   Diskten belleğe yükleniyor... Lütfen bekleyin.")
        try:
            loaded_store = InMemoryDocumentStore.load_from_disk(str(store_path))
            print(f"✅ {loaded_store.count_documents()} chunk başarıyla belleğe alındı!")
            return loaded_store
        except Exception as e:
            print(f"⚠️ Diskten okuma hatası, baştan işlenecek: {e}")

    # 2. Hazır veritabanı yoksa veya hata verdiyse PDF'leri işle
    pdf_files = get_pdf_files(pdf_dir)

    if not pdf_files:
        print(f"⚠️  {config.RAW_PDF_DIR} klasöründe PDF bulunamadı!")
        return document_store

    print(f"\n{'='*60}")
    print(f"📚 AOF Belge İşleme (Ingestion)")
    print(f"{'='*60}")
    print(f"📁 PDF Klasörü: {config.RAW_PDF_DIR}")
    print(f"📄 Toplam PDF: {len(pdf_files)}")
    print(f"🔤 Embedding Modeli: {config.EMBEDDING_MODEL}")
    unit = "cümle" if config.CHUNK_SPLIT_BY == "sentence" else "kelime"
    print(f"✂️  Chunk Boyutu: {config.CHUNK_SIZE} {unit} (overlap: {config.CHUNK_OVERLAP})")
    print(f"{'='*60}\n")

    pipeline = build_ingestion_pipeline(document_store)

    # PDF'leri batch'ler halinde işle
    for i in tqdm(range(0, len(pdf_files), batch_size), desc="PDF İşleniyor"):
        batch = pdf_files[i:i + batch_size]
        sources = [str(p) for p in batch]

        try:
            result = pipeline.run({
                "converter": {"sources": sources}
            })
            written = result.get("writer", {}).get("documents_written", 0)
            for pdf_path in batch:
                print(f"  ✅ {pdf_path.name} → {written} chunk yazıldı")
        except Exception as e:
            for pdf_path in batch:
                print(f"  ❌ {pdf_path.name} — Hata: {e}")

    total_docs = document_store.count_documents()
    print(f"\n{'='*60}")
    print(f"✅ İşlem tamamlandı!")
    print(f"📊 Document Store'daki toplam chunk sayısı: {total_docs}")
    
    # 3. İşlenen veritabanını diske kaydet
    try:
        document_store.save_to_disk(str(store_path))
        print(f"💾 Veritabanı diske başarıyla kaydedildi: {store_path.name}")
        print("   (Sonraki çalıştırmalarda beklemenize gerek kalmayacak)")
    except Exception as e:
        print(f"⚠️ Veritabanı diske kaydedilemedi: {e}")
        
    print(f"{'='*60}\n")

    return document_store


if __name__ == "__main__":
    store = run_ingestion()
    print(f"Document Store'da {store.count_documents()} doküman var.")
