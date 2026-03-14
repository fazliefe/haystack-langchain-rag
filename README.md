# ⚖️ Haystack vs LangChain: RAG Kıyaslama Platformu

Açık Öğretim Fakültesi (AOF) ders kitapları gibi geniş metin veri setleri üzerinde **Haystack 2.x** ve **LangChain** framework'lerinin RAG (Retrieval-Augmented Generation) performanslarını, token maliyetlerini ve gecikme (latency) sürelerini yan yana kıyaslayan gelişmiş bir analiz platformu. 

![AOF RAG UI](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/Groq-LLaMA3--70B-f55036?style=for-the-badge)

## 🌟 Neden Bu Proje?

Büyük Dil Modelleri (LLM) ile sohbet tabanlı kurumsal asistanlar (RAG) geliştirirken kullanılacak framework'ü (LangChain, Haystack, LlamaIndex vb.) seçmek kritik bir karardır. Bu proje, aynı belgeler (AOF kitapları) ve aynı sorgular için **farklı pipeline'ların gerçek dünya metriklerini (süre ve maliyet) canlı test etmek için tasarlanmıştır**.

### Ana Özellikler
- 🥊 **Canlı VS Modu:** Aynı soruyu eş zamanlı olarak hem Haystack hem de LangChain üzerinden Groq API'ye gönderip sonuçları, yanıt sürelerini (sn) ve token / maliyet harcamalarını yan yana listeler.
- 📚 **Gelişmiş Veri İşleme:** `ingest.py` ile PDF'ler chunk'lara bölünür, *Sentence-Transformers* modeliyle embedding çıkartılır ve bellek içi (In-Memory) doküman mağazasına kaydedilir.
- 📊 **Token ve Maliyet Analizi:** Her istek sonrasında LLM tabanlı input/output token harcamaları yakalanarak güncel kur bazında $ ve ₺ cinsinden maliyet çıkarılır.
- 🔍 **Langfuse Entegrasyonu:** Her LLM etkileşimi, süreleri ve model maliyetleri Langfuse üzerinde takip edilir (Tracing).
- 🎨 **Asistan Profilleri:** "Detaylı Açıklama", "Sınav Odaklı" veya "Kod Yazıcı" gibi farklı prompt profillerini anında seçebilme.

---

## 📂 Dosya ve Klasör Yapısı

Platform çok temiz ve modüler bir mimariye sahiptir. Tüm gereksiz dosyalar temizlenmiş, projenin özüne odaklanılmıştır.

```bash
haystack-vs-langchain-rag/
├── raw/                         # İşlenecek olan kaynak AOF PDF kitaplarının konulacağı klasör.
├── .env                         # API anahtarları (Groq, HF, Langfuse) çevresel değişkenleri.
├── aof_document_store.json      # Ingest işleminden sonra oluşan vektörel veritabanı yedeği.
├── app.py                       # CLI (Terminal) üzerinden RAG sistemini kullanmak için arayüz.
├── config.py                    # Proje içi merkezi yapılandırmalar (Model ayarları, chunk size vb.)
├── evaluate.py                  # Otomatik test seti ile modellerin performansını Langfuse'a basan script.
├── ingest.py                    # raw/ içindeki PDF'leri temizleyip embedding'e çeviren ön işleme aracı.
├── langchain_pipeline.py        # LangChain ve Groq kullanılarak hazırlanan RAG zinciri.
├── langfuse_integration.py      # Langfuse (Observability/Egzaminasyon) bağlantı yöneticisi.
├── prompts.py                   # LLM'nin kişiliğini ve cevap formatını belirleyen prompt profilleri.
├── rag_pipeline.py              # Haystack 2.x kullanılarak hazırlanan RAG zinciri.
├── requirements.txt             # Gerekli kütüphaneleri içeren kurulum dosyası.
└── ui.py                        # Streamlit ile geliştirilen ana web arayüzü dosyası.
```

---

## 🛠️ Kurulum

Sistemi yerel makinenizde çalıştırmak için aşağıdaki adımları sırasıyla uygulayın.

### 1. Gereksinimler
Sisteminizde `Python 3.10` veya üzeri bir sürümün yüklü olduğundan emin olun.

### 2. Projeyi Klonlayın ve Sanal Ortam Oluşturun
```bash
# Proje dizinine gidin
cd haystack-vs-langchain-rag

# Sanal ortamı oluşturun ve aktif edin
python -m venv venv
venv\Scripts\activate      # Windows için
# source venv/bin/activate # Linux/MacOS için
```

### 3. Paketleri Yükleyin
```bash
pip install -r requirements.txt
```

### 4. API Anahtarlarını Ayarlayın
Proje kök dizinindeki `.env.example` dosyasının adını `.env` olarak değiştirin ve ilgili anahtarları girin:
```env
GROQ_API_KEY=your_groq_api_key_here
LANGFUSE_PUBLIC_KEY=your_langfuse_pk_here
LANGFUSE_SECRET_KEY=your_langfuse_sk_here
LANGFUSE_HOST=https://cloud.langfuse.com
```
*Not: Hugging Face Tokenizer/Embedding için `config.py` içerisinde varsayılan token mevcuttur.*

---

## 🚀 Kullanım Adımları

### Adım 1: Belgeleri Sisteme Yükleme (Ingestion)
İlk aşamada `raw/` klasörü içerisindeki PDF'leri parçalara (chunk) bölüp, embedding vektörlerini oluşturmanız gerekmektedir.
```bash
python ingest.py
```
> Bu işlem tamamlandığında `aof_document_store.json` isimli bir dosya oluşacaktır. Bu sayede veriler her başlatmada tekrar işlenmez.

### Adım 2: Web Arayüzünü Başlatma (Streamlit)
Hem LangChain hem de Haystack pipeline'larını yan yana test edebileceğiniz harika Streamlit arayüzünü açmak için:
```bash
streamlit run ui.py
```
*(Varsayılan tarayıcınızda `localhost:8501` adresinde açılacaktır.)*

### Alternatif: Terminalden (CLI) Kullanım
Eğer arayüzsüz bir test yapmak isterseniz doğrudan:
```bash
python app.py
```

---

## 🔬 Değerlendirme ve Tracing (Evaluation)

Eğer belirli bir soru seti üzerinde Haystack pipeline'ınızın genel başarısını Langfuse üzerinden izlemek isterseniz:
```bash
# Değerlendirme setini tetikleme
python evaluate.py --experiment "baseline_test_1"
```
Bu adımla Langfuse dashboard'unuzdan, her sorgunun gecikmesini, score oranlarını ve chain yapısını grafikle görebilirsiniz.

---

## ⚙️ Teknolojiler

| Bileşen | Kullanılan Teknoloji |
| :--- | :--- |
| **RAG Çatıları** | Haystack 2.x & LangChain |
| **LLM Sağlayıcısı** | Groq API (Kısmi: `llama-3.3-70b-versatile`) |
| **Embedding** | sentence-transformers (Paraphrase Multilingual) |
| **Vektör Veritabanı** | InMemoryDocumentStore (Haystack) |
| **Gözlemlenebilirlik** | Langfuse |
| **Arayüz (UI)** | Streamlit |
