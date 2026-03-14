"""
AOF-Haystack RAG Sistemi — Web Arayüzü (Streamlit)

Terminal yerine tarayıcı tabanlı sohbet arayüzü sağlar.
2 Pipeline Kıyaslaması: Haystack (Groq) vs LangChain (Groq)

Kullanım: streamlit run ui.py
"""
import streamlit as st
import time
import sys
import os

# --- Tema ve Sayfa Ayarları ---
st.set_page_config(
    page_title="AOF RAG Asistanı",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Gerekli kütüphaneleri yüklemeden hata vermemesi için lazy load yapıyoruz
try:
    from src import config
    from ingest import run_ingestion
    from src.rag_pipeline import build_rag_pipeline, query_rag
    from src.prompts import PROMPT_PROFILES
except ImportError as e:
    st.error(f"Gerekli paketler bulunamadı: {e}")
    st.stop()


# (SPQ Kullanılabilirlik Kontrolü kaldırıldı)


# ─── Cache'lenmiş Fonksiyonlar (Hız İçin) ───────────────────

@st.cache_resource(show_spinner=False)
def get_document_store():
    """PDF'leri indeksler ve hafızada tutar. Sadece 1 kere çalışır."""
    with st.spinner("Kitaplar belleğe yükleniyor ve vektörel veritabanı hazırlanıyor..."):
        store = run_ingestion()
    return store


@st.cache_resource(show_spinner=False)
def get_pipelines(_store, prompt_profile="default"):
    """
    Sadece Haystack RAG Pipeline'ını kurup döndürür. (Langchain zaten anlık oluşturuluyor)
    """
    pipelines = {}
    with st.spinner(f"🚀 Haystack Pipeline'ı hazırlanıyor..."):
        pipelines["haystack"] = build_rag_pipeline(_store, enable_tracing=True, prompt_profile=prompt_profile)
            
    return pipelines


# ─── Sidebar (Yan Menü Ayarları) ─────────────────────────────

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/330/330062.png", width=80)
    st.title("Framework Kıyaslaması")
    st.markdown("Haystack ve LangChain yapılarını (ve maliyetlerini) yan yana test edin.")
    
    st.divider()
    
    # --- Durum Bilgisi ---
    st.subheader("🧭 Görünüm")
    st.info("RAG Sohbet Modu Aktif")
    page_selection = "RAG Sohbet (Modeller)"
    st.divider()
    
    # Kıyaslama Ayarı
    st.subheader("⚖️ Kıyaslama Modu")
    run_langchain_too = st.checkbox(
        "LangChain ile de Çalıştır", 
        value=True, 
        help="Aynı soru hem Haystack'e hem de LangChain RAG pipeline'ına gider ve token maliyetleri yan yana gösterilir."
    )
    
    # SPQ Kıyaslama
    # SPQ ile ilgili tüm ayarlar kaldırıldı.

    st.divider()
    
    # Prompt Profili
    st.subheader("🎯 Asistan Profili")
    profile_names = list(PROMPT_PROFILES.keys())
    profile_descriptions = {k: v["name"] for k, v in PROMPT_PROFILES.items()}
    
    selected_profile_key = st.selectbox(
        "Bağlam ve Üslup",
        options=profile_names,
        format_func=lambda x: profile_descriptions[x],
        index=0,
        help="Asistanın size nasıl cevap vereceğini belirler (örn: detaylı, sınav odaklı vs.)"
    )
    
    st.caption(f"_{PROMPT_PROFILES[selected_profile_key]['description']}_")

    st.divider()
    st.markdown("`v2.0.0` • AOF-Haystack + LangChain")


# (Parser sayfası kaldırıldı)

# ─── Ana Sistem Yüklemesi ───────────────────────────────────

# 1. Dokümanları Yükle
store = get_document_store()

# 2. Pipeline'ları yükle
pipelines = get_pipelines(store, prompt_profile=selected_profile_key)

# (SPQ Pipeline yüklemesi kaldırıldı)


# ─── Ana Ekran (Sohbet UI) ──────────────────────────────────

# Başlık — aktif modelleri göster
active_models = ["Haystack (Groq)"]
if run_langchain_too:
    active_models.append("LangChain (Groq)")

st.title("📚 AOF RAG: Framework Kıyaslaması")
st.markdown(f"**Aktif Pipeline'lar:** {' vs '.join(active_models)}")

# Sohbet geçmişini Session State'te tut
if "messages" not in st.session_state:
    st.session_state.messages = []

# Eski mesajları ekrana çiz
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Yeni Kullanıcı Mesajı
if prompt := st.chat_input("Ders kitabına dair bir sorun yazın..."):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Sütun sayısını belirle
        num_cols = 1
        if run_langchain_too:
            num_cols += 1
        
        if num_cols == 2:
            col1, col2 = st.columns(2)
            col3 = None
        else:
            col1 = st.container()
            col2 = None
            col3 = None

        # 1. Dokümanları Çekme (Her model için ortak ve adil olması için)
        docs_haystack = []
        with st.spinner("Dokümanlar aranıyor..."):
            try:
                pipe = pipelines["haystack"]
                embedder = pipe.get_component("text_embedder")
                retriever = pipe.get_component("retriever")
                
                emb_res = embedder.run(text=prompt)
                doc_res = retriever.run(query_embedding=emb_res["embedding"])
                docs_haystack = doc_res["documents"]
            except Exception as e:
                st.error(f"Dokümanlar bulunurken hata: {e}")

        # ═══════════════════════════════════════════════════
        # 2. HAYSTACK Pipeline Çalıştırması
        # ═══════════════════════════════════════════════════
        haystack_final = ""
        with col1:
            st.subheader("🟠 Haystack (Groq)")
            haystack_placeholder = st.empty()
            with st.spinner("Haystack cevap üretiyor..."):
                start_time = time.time()
                try:
                    res_h = query_rag(pipelines["haystack"], prompt)
                    elapsed_h = time.time() - start_time
                    ans_h = res_h.get("llm", {}).get("replies", ["Cevap üretilemedi."])[0]
                    
                    # Token bilgisini çıkar (Groq formatı)
                    meta_h = res_h.get("llm", {}).get("meta", [{}])[0]
                    token_str = ""
                    
                    if meta_h:
                        usage = meta_h.get("usage", {})
                        p_tokens = usage.get("prompt_tokens") or meta_h.get("prompt_tokens", 0)
                        c_tokens = usage.get("completion_tokens") or meta_h.get("completion_tokens", 0)
                        t_tokens = usage.get("total_tokens") or meta_h.get("total_tokens", 0)
                        
                        if t_tokens > 0:
                            cost_usd = (p_tokens * 0.59 / 1_000_000) + (c_tokens * 0.79 / 1_000_000)
                            cost_tl = cost_usd * 35.0  # Kur
                            token_str = f" | 🪙 Token: {t_tokens} (💸 ${cost_usd:.5f} / {cost_tl:.4f} ₺)"
                            
                    haystack_final = f"{ans_h}\n\n*(⏱️ {elapsed_h:.2f}s | 📚 {len(docs_haystack)} kaynak{token_str})*"
                    haystack_placeholder.markdown(haystack_final)
                except Exception as e:
                    haystack_final = f"❌ Hata: {str(e)}"
                    haystack_placeholder.error(haystack_final)

        # ═══════════════════════════════════════════════════
        # 3. LANGCHAIN Pipeline Çalıştırması
        # ═══════════════════════════════════════════════════
        langchain_final = None
        if run_langchain_too and col2:
            with col2:
                st.subheader("🦜 LangChain (Groq)")
                langchain_placeholder = st.empty()
                with st.spinner("LangChain cevap üretiyor..."):
                    try:
                        from src.langchain_pipeline import query_langchain_rag
                        
                        lc_res = query_langchain_rag(prompt, retrieved_docs=docs_haystack, prompt_profile=selected_profile_key)
                        
                        ans_lc = lc_res["reply"]
                        elapsed_lc = lc_res["latency_seconds"]
                        p_t = lc_res["prompt_tokens"]
                        c_t = lc_res["completion_tokens"]
                        tot_t = lc_res["total_tokens"]
                        
                        cost_usd_lc = (p_t * 0.59 / 1_000_000) + (c_t * 0.79 / 1_000_000)
                        cost_tl_lc = cost_usd_lc * 35.0
                        
                        token_str_lc = f" | 🪙 Token: {tot_t} (💸 ${cost_usd_lc:.5f} / {cost_tl_lc:.4f} ₺)"
                        langchain_final = f"{ans_lc}\n\n*(⏱️ {elapsed_lc:.2f}s | 📚 {len(docs_haystack)} kaynak{token_str_lc})*"
                        langchain_placeholder.markdown(langchain_final)
                    except Exception as e:
                        langchain_final = f"❌ Hata: {str(e)}"
                        langchain_placeholder.error(langchain_final)

        # (SPQ Pipeline Çalıştırması kaldırıldı)

        # ═══════════════════════════════════════════════════
        # 5. Kaynak Dokümanlar (Ortak)
        # ═══════════════════════════════════════════════════
        if docs_haystack:
            with st.expander("📄 İlgili Kaynak Dokümanlar"):
                for doc in docs_haystack:
                    doc_name = doc.meta.get("file_path", doc.meta.get("source", "Bilinmiyor")).split("/")[-1].split("\\")[-1]
                    st.info(f"**Kaynak:** {doc_name}\n\n*\"{doc.content[:200]}...\"*")

        # ═══════════════════════════════════════════════════
        # 6. Performans Karşılaştırma Tablosu
        # ═══════════════════════════════════════════════════
        if run_langchain_too:
            with st.expander("📊 Performans Karşılaştırması"):
                comparison_data = {
                    "Metrik": ["Framework", "Model", "Süre (s)", "Maliyet", "Konum"],
                    "Haystack": [
                        "Haystack 2.x",
                        config.GROQ_MODEL,
                        f"{elapsed_h:.2f}" if 'elapsed_h' in dir() else "N/A",
                        "API (ücretli)" if 'elapsed_h' in dir() else "N/A",
                        "☁️ Bulut (Groq)"
                    ],
                }
                
                if run_langchain_too and langchain_final and not langchain_final.startswith("❌"):
                    comparison_data["LangChain"] = [
                        "LangChain",
                        config.GROQ_MODEL,
                        f"{elapsed_lc:.2f}" if 'elapsed_lc' in dir() else "N/A",
                        "API (ücretli)" if 'elapsed_lc' in dir() else "N/A",
                        "☁️ Bulut (Groq)"
                    ]
                
        # State'e kaydet
        log_content = f"**Haystack:** {haystack_final}"
        if langchain_final:
            log_content += f"\n\n---\n\n**LangChain:** {langchain_final}"
            
        st.session_state.messages.append({
            "role": "assistant",
            "content": log_content
        })
