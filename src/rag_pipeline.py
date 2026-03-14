"""
AOF-Haystack — RAG Pipeline

Haystack 2.x pipeline: Query Embedding → Retrieval → Prompt → LLM → Answer
Langfuse tracing opsiyonel olarak eklenir.
Prompt profilleri prompts.py'den alınır.
"""
from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.embedders import SentenceTransformersTextEmbedder, HuggingFaceAPITextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack.utils import Secret

from src import config
from src.prompts import get_full_template
from src.langfuse_integration import get_langfuse_tracer


def build_rag_pipeline(
    document_store: InMemoryDocumentStore,
    enable_tracing: bool = True,
    prompt_profile: str = None,
) -> Pipeline:
    """
    RAG pipeline'ı oluşturur.

    Bileşenler:
    1. tracer (opsiyonel) — Langfuse tracing
    2. text_embedder — Sorguyu vektöre çevirir (HF API)
    3. retriever — Benzer dokümanları getirir
    4. prompt_builder — RAG prompt'u oluşturur (prompts.py'den)
    5. llm — Cevap üretir (Groq API)

    Args:
        document_store: Dokümanları içeren store.
        enable_tracing: Langfuse tracing açık/kapalı.
        prompt_profile: Prompt profili (default, detailed, concise, exam, code, comparison).

    Returns:
        Haystack Pipeline.
    """
    if prompt_profile is None:
        prompt_profile = config.PROMPT_PROFILE

    pipeline = Pipeline()

    # Langfuse Tracing (opsiyonel)
    if enable_tracing:
        tracer = get_langfuse_tracer()
        if tracer:
            pipeline.add_component("tracer", tracer)

    # 1) Sorgu Embedding — HuggingFace Inference API
    pipeline.add_component("text_embedder", HuggingFaceAPITextEmbedder(
        api_type="serverless_inference_api",
        api_params={"model": config.EMBEDDING_MODEL},
        token=Secret.from_token(config.HF_API_KEY),
    ))

    # 2) Retrieval
    pipeline.add_component("retriever", InMemoryEmbeddingRetriever(
        document_store=document_store,
        top_k=config.TOP_K,
    ))

    # 3) Prompt Builder — prompts.py'den profil alınır
    prompt_template = get_full_template(prompt_profile)
    pipeline.add_component("prompt_builder", PromptBuilder(
        template=prompt_template,
        required_variables=["query", "documents"]
    ))

    # 4) LLM Generator (Groq API — OpenAI uyumlu)
    llm = OpenAIGenerator(
        api_key=Secret.from_token(config.GROQ_API_KEY),
        model=config.GROQ_MODEL,
        api_base_url="https://api.groq.com/openai/v1",
        generation_kwargs={
            "max_tokens": 1024,
            "temperature": 0.3,
        },
    )
    pipeline.add_component("llm", llm)

    # Bağlantılar
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "llm")

    return pipeline


def query_rag(
    pipeline: Pipeline,
    query: str,
) -> dict:
    """
    RAG pipeline'ını çalıştırır.

    Args:
        pipeline: build_rag_pipeline ile oluşturulmuş pipeline.
        query: Kullanıcının sorusu.

    Returns:
        Pipeline sonucu (cevap ve retrieval bilgileri).
    """
    result = pipeline.run({
        "text_embedder": {"text": query},
        "prompt_builder": {"query": query},
    })
    return result
