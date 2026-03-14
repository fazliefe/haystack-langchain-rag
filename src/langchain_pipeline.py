"""
AOF-Haystack — LangChain Kıyaslama Modülü
Bu modül Haystack ile LangChain arasındaki farkı (hız, token maliyeti, yapı)
kıyaslayabilmek için LangChain'in RAG Prompt mekanizmasını simüle eder.
"""
import time
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src import config
from src.prompts import get_full_template

def build_langchain_groq(model_name=config.GROQ_MODEL, temperature=0.3):
    """LangChain Groq (Llama 3) LLM objesini oluşturur."""
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=model_name,
        temperature=temperature,
        max_tokens=1024,
    )

def query_langchain_rag(query: str, retrieved_docs: list, prompt_profile: str = "default"):
    """
    Haystack'ten gelen aynı dökümanları kullanarak LangChain üzerinden cevap ve maliyet üretir.
    
    Args:
        query: Kullanıcının sorusu
        retrieved_docs: Haystack'in bulduğu (InMemoryEmbeddingRetriever) döküman objeleri listesi.
        prompt_profile: Kullanılacak prompt şablonu.
        
    Returns:
        dict: cevap, süre ve token kullanım detayları.
    """
    llm = build_langchain_groq()
    
    # Haystack prompt'unu LangChain formatına uyarla
    raw_template = get_full_template(prompt_profile)
    
    # Adil bir kıyaslama için Haystack'in %100 aynısı olan prompt metnini oluşturmalıyız
    # Bunun için doğrudan Jinja2 kullanıp şablonu render ediyoruz (Haystack de arkada bunu yapıyor)
    from jinja2 import Template
    jinja_template = Template(raw_template)
    
    final_prompt_str = jinja_template.render(documents=retrieved_docs, query=query)
    
    # Langchain'de ChatPromptTemplate yerine direkt bu stringi HumanMessage olarak yollayabiliriz
    from langchain_core.messages import HumanMessage
    messages = [HumanMessage(content=final_prompt_str)]
    
    # Zincir (Chain): Yok, direkt LLM'i çağırıyoruz

    
    # Tokenları ve maliyeti izlemek için callback kullanıyoruz
    start_time = time.time()
    
    # Not: ChatGroq, OpenAI standartlarını kullandığı için OpenAI Callback çalışabilir,
    # fakat tamamen güvenilir olması adına raw response içinden metadata çekiyoruz.
    raw_response = llm.invoke(messages)
    answer = raw_response.content
    
    elapsed = time.time() - start_time
    
    meta = raw_response.response_metadata
    usage = meta.get("token_usage", {})
    
    p_tokens = usage.get("prompt_tokens", 0)
    c_tokens = usage.get("completion_tokens", 0)
    t_tokens = usage.get("total_tokens", 0)
    
    return {
        "reply": answer,
        "latency_seconds": round(elapsed, 3),
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "total_tokens": t_tokens
    }
