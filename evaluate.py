"""
AOF-Haystack — Değerlendirme (Evaluation) Modülü

Farklı RAG konfigürasyonlarını bir soru seti üzerinde çalıştırır
ve sonuçları Langfuse'a gönderir.

Desteklenen modlar:
  - groq     → Groq API ile RAG
"""
import time
import json
from pathlib import Path

from haystack.document_stores.in_memory import InMemoryDocumentStore

from src import config
from ingest import run_ingestion
from src.rag_pipeline import build_rag_pipeline, query_rag
from src.langfuse_integration import get_langfuse_client, flush_langfuse

import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass


# ─── Örnek Değerlendirme Soru Seti ───────────────────────
EVAL_QUESTIONS = [
    "Python'da liste veri tipi nedir ve nasıl kullanılır?",
    "HTML'de form elemanları nelerdir?",
    "Veritabanı normalizasyonu nedir? Kaç normal form vardır?",
    "CSS ile responsive tasarım nasıl yapılır?",
    "Algoritma karmaşıklığı nedir? Big-O notasyonunu açıkla.",
    "Web sunucu programlama nedir? Örnekler ver.",
    "Coğrafi bilgi sistemleri (CBS) nedir?",
    "JavaScript'te değişken tanımlama yöntemlerini açıkla.",
    "Nesne yönelimli programlamanın temel prensipleri nelerdir?",
    "İşlem tablosu programlama (Excel VBA) nedir?",
]


def _run_single_evaluation(
    pipeline,
    questions: list[str],
    experiment_name: str,
    llm_label: str,
) -> list[dict]:
    """Tek bir pipeline üzerinde soruları çalıştırır."""
    results = []

    for i, question in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {question[:60]}...")

        start_time = time.time()
        try:
            result = query_rag(pipeline, question)
            elapsed = time.time() - start_time

            # Cevabı çıkar
            llm_output = result.get("llm", {})
            replies = llm_output.get("replies", [])
            answer = replies[0] if replies else "Cevap üretilemedi."

            # Meta bilgileri (SPQ varsa compression stats vb.)
            meta_list = llm_output.get("meta", [{}])
            llm_meta = meta_list[0] if meta_list else {}

            # Retrieval sonuçları
            retriever_output = result.get("retriever", {})
            retrieved_docs = retriever_output.get("documents", [])
            num_retrieved = len(retrieved_docs)

            eval_result = {
                "question": question,
                "answer": answer,
                "num_retrieved_docs": num_retrieved,
                "latency_seconds": round(elapsed, 2),
                "experiment": experiment_name,
                "llm": llm_label,
                "config": {
                    "top_k": config.TOP_K,
                    "chunk_size": config.CHUNK_SIZE,
                    "chunk_overlap": config.CHUNK_OVERLAP,
                    "embedding_model": config.EMBEDDING_MODEL,
                },
                "llm_meta": llm_meta,
            }
            results.append(eval_result)
            print(f"    ✅ {elapsed:.1f}s | {num_retrieved} doküman")

        except Exception as e:
            elapsed = time.time() - start_time
            results.append({
                "question": question,
                "answer": f"HATA: {e}",
                "num_retrieved_docs": 0,
                "latency_seconds": round(elapsed, 2),
                "experiment": experiment_name,
                "llm": llm_label,
                "error": str(e),
            })
            print(f"    ❌ Hata: {e}")

    return results


def run_evaluation(
    document_store: InMemoryDocumentStore,
    questions: list[str] = None,
    experiment_name: str = "default",
    enable_tracing: bool = True,
) -> list[dict]:
    """
    Soru setini çalıştırır ve sonuçları toplar.

    Args:
        document_store: Doküman store.
        questions: Sorular.
        experiment_name: Langfuse tag.
        enable_tracing: Langfuse tracing.

    Returns:
        Sonuç listesi.
    """
    if questions is None:
        questions = EVAL_QUESTIONS

    langfuse_client = get_langfuse_client() if enable_tracing else None
    all_results = []

    print(f"\n{'='*60}")
    print(f"📊 Değerlendirme Başlatılıyor")
    print(f"   Experiment: {experiment_name}")
    print(f"   Mod: {mode}")
    print(f"   Soru Sayısı: {len(questions)}")
    print(f"{'='*60}\n")

    # ─── Groq API ile değerlendirme ───────────────────────
    print(f"\n🌐 Groq API ile değerlendirme ({config.GROQ_MODEL})...")
    groq_pipeline = build_rag_pipeline(document_store, enable_tracing=enable_tracing)
    groq_results = _run_single_evaluation(
        groq_pipeline, questions,
        experiment_name=f"{experiment_name}_groq",
        llm_label=f"groq/{config.GROQ_MODEL}",
    )
    all_results.extend(groq_results)

    # ─── Sonuçları kaydet ─────────────────────────────────
    output_path = config.BASE_DIR / f"eval_results_{experiment_name}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n📁 Sonuçlar kaydedildi: {output_path}")

    if langfuse_client:
        flush_langfuse(langfuse_client)

    # ─── Özet ─────────────────────────────────────────────
    _print_summary(all_results, "groq")

    return all_results


def _print_summary(results: list[dict], mode: str):
    """Değerlendirme özetini yazdırır."""
    print(f"\n{'='*60}")
    print(f"📊 Değerlendirme Özeti")
    print(f"{'='*60}")

    # LLM'e göre grupla
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[r.get("llm", "unknown")].append(r)

    for llm_label, group in grouped.items():
        successes = [r for r in group if "error" not in r]
        errors = len(group) - len(successes)
        avg_latency = (
            sum(r["latency_seconds"] for r in successes) / len(successes)
            if successes else 0
        )

        print(f"\n  🤖 {llm_label}")
        print(f"     Başarılı: {len(successes)}/{len(group)}")
        print(f"     Ortalama Gecikme: {avg_latency:.2f}s")
        print(f"     Hatalar: {errors}")

        print(f"     Hatalar: {errors}")

    if mode == "compare" and len(grouped) >= 2:
        print(f"\n  ⚖️  Karşılaştırma:")
        labels = list(grouped.keys())
        for i, l1 in enumerate(labels):
            for l2 in labels[i+1:]:
                s1 = [r for r in grouped[l1] if "error" not in r]
                s2 = [r for r in grouped[l2] if "error" not in r]
                if s1 and s2:
                    avg1 = sum(r["latency_seconds"] for r in s1) / len(s1)
                    avg2 = sum(r["latency_seconds"] for r in s2) / len(s2)
                    faster = l1 if avg1 < avg2 else l2
                    diff = abs(avg1 - avg2)
                    print(f"     {faster} ortalama {diff:.2f}s daha hızlı")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AOF RAG Değerlendirme")
    parser.add_argument(
        "--experiment", type=str, default="baseline",
        help="Experiment adı (Langfuse tag)"
    )
    parser.add_argument(
        "--no-tracing", action="store_true",
        help="Langfuse tracing'i devre dışı bırak"
    )
    args = parser.parse_args()

    # Belgeler
    print("📚 Belgeler yükleniyor...")
    store = run_ingestion()

    # Çalıştır
    run_evaluation(
        document_store=store,
        experiment_name=args.experiment,
        enable_tracing=not args.no_tracing,
    )
