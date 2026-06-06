# ⚖️ nolimit-ds-test — RAG Chatbot UU ITE Indonesia

> **NoLimit Indonesia — Data Scientist Hiring Test**  
> Task: **C. Chatbot (RAG)** — Q&A berbasis dokumen UU ITE menggunakan Retrieval-Augmented Generation

---

## 📌 Deskripsi Proyek

Chatbot ini memungkinkan pengguna bertanya seputar **Undang-Undang Informasi dan Transaksi Elektronik (UU ITE)** Indonesia dan mendapatkan jawaban yang akurat dengan **referensi pasal dan halaman** yang spesifik.

### Dokumen yang Digunakan
| Dokumen | Keterangan |
|---|---|
| UU No. 1 Tahun 2024 | Perubahan Kedua atas UU ITE |
| UU No. 19 Tahun 2016 | Perubahan atas UU ITE |
| UU No. 11 Tahun 2008 | UU ITE (original) |

**Sumber:** [JDIH DPR RI](https://www.dpr.go.id/jdih) / [JDIH Kemenkumham](https://jdih.kemenkumham.go.id)  
**Lisensi:** Dokumen resmi pemerintah Indonesia, domain publik.

---

## 🏗️ Arsitektur Pipeline (RAG)

```
PDF Files (3 UU ITE)
        │
        ▼
 ┌─────────────────┐
 │  PDF Parsing    │  PyMuPDF — ekstrak teks per halaman
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │  Text Chunking  │  512 chars / chunk, overlap 100 chars
 └────────┬────────┘
          │
          ▼
 ┌─────────────────────────────┐
 │  Embedding Model            │  intfloat/multilingual-e5-large
 │  (HuggingFace Transformers) │  via sentence-transformers
 └────────┬────────────────────┘
          │ 1024-dim vectors
          ▼
 ┌─────────────────┐
 │  FAISS Index    │  IndexFlatIP (cosine similarity)
 │  (Vector Store) │  disimpan ke disk (.bin + .pkl)
 └────────┬────────┘
          │
    ┌─────┴────────────────────────┐
    │  Query Time (saat user tanya) │
    └─────┬────────────────────────┘
          │
          ▼
 ┌─────────────────┐
 │  Query Embed    │  "query: {teks}" prefix untuk e5
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │  FAISS Search   │  Top-5 chunks paling relevan
 └────────┬────────┘
          │
          ▼
 ┌─────────────────────────────┐
 │  Prompt Construction        │  konteks + pertanyaan
 └────────┬────────────────────┘
          │
          ▼
 ┌─────────────────────────────┐
 │  Groq API                   │  llama-3.3-70b-versatile
 │  (LLM Generation)           │  jawaban + sitasi sumber
 └────────┬────────────────────┘
          │
          ▼
    Jawaban + Sumber (file, halaman)
```

---

## 🛠️ Tech Stack

| Komponen | Library/Model |
|---|---|
| PDF Parsing | PyMuPDF (`fitz`) |
| Embedding | `intfloat/multilingual-e5-large` (HuggingFace) |
| Vector Store | FAISS (`faiss-cpu`) |
| LLM | Groq API — `llama-3.3-70b-versatile` |
| UI (Bonus) | Streamlit |

---

## 📂 Struktur Proyek

```
nolimit-ds-test-<nama>/
├── notebook.ipynb       # Main notebook (demo end-to-end)
├── rag_engine.py        # Core RAG logic (shared by notebook & app)
├── app.py               # Streamlit web app (bonus)
├── requirements.txt     # Python dependencies
├── README.md            # Dokumentasi ini
├── flowchart.png        # Flowchart pipeline (mandatory)
└── data/
    ├── uu_ite_2024.pdf  # UU No. 1 Tahun 2024
    ├── uu_ite_2016.pdf  # UU No. 19 Tahun 2016
    └── uu_ite_2008.pdf  # UU No. 11 Tahun 2008
```

---

## 🚀 Setup & Cara Menjalankan

### Prerequisites
- Python 3.10+
- Groq API Key gratis dari [console.groq.com](https://console.groq.com)

### 1. Clone repo
```bash
git clone https://github.com/<username>/nolimit-ds-test-<nama>.git
cd nolimit-ds-test-<nama>
```

### 2. Buat virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Siapkan PDF files
Taruh 3 file PDF UU ITE ke dalam folder `data/`:
```
data/
├── uu_ite_2024.pdf
├── uu_ite_2016.pdf
└── uu_ite_2008.pdf
```

### 5. Jalankan Notebook
Buka `notebook.ipynb` di VSCode atau Jupyter, lalu jalankan sel-selnya secara berurutan.  
Masukkan Groq API Key saat diminta.

### 6. Jalankan Streamlit App (Bonus)
```bash
streamlit run app.py
```
Kemudian buka browser ke `http://localhost:8501`  
Masukkan Groq API Key di sidebar, klik "Inisialisasi Chatbot", dan mulai bertanya!

---

## 💬 Contoh Output Q&A

**Q: Apa sanksi pidana untuk penyebaran konten hoaks di internet?**
```
💬 JAWABAN:
Berdasarkan UU No. 1 Tahun 2024 Pasal 28 ayat (1), setiap orang yang dengan sengaja 
menyebarkan berita bohong atau informasi menyesatkan yang mengakibatkan kerugian konsumen 
dalam Transaksi Elektronik dapat dipidana dengan pidana penjara paling lama 6 (enam) tahun 
dan/atau denda paling banyak Rp1.000.000.000,00 (satu miliar rupiah).

📎 SUMBER:
• uu_ite_2024.pdf — Halaman 15 (score: 0.9123)
• uu_ite_2016.pdf — Halaman 9  (score: 0.8871)
```

**Q: Apa yang dimaksud dengan tanda tangan elektronik?**
```
💬 JAWABAN:
Menurut Pasal 1 angka 12 UU ITE, Tanda Tangan Elektronik adalah tanda tangan yang terdiri 
atas Informasi Elektronik yang dilekatkan, terasosiasi atau terkait dengan Informasi 
Elektronik lainnya yang digunakan sebagai alat verifikasi dan autentikasi...

📎 SUMBER:
• uu_ite_2008.pdf — Halaman 3  (score: 0.9401)
• uu_ite_2024.pdf — Halaman 4  (score: 0.9178)
```

---

## 🏆 Fitur Bonus
- ✅ **Streamlit App** — UI chat yang interaktif dengan riwayat percakapan
- ✅ **Suggested Questions** — pertanyaan contoh untuk memulai
- ✅ **Source Citations** — setiap jawaban menyebutkan nama file dan halaman

---

## 👤 Author
Dibuat untuk NoLimit Indonesia DS Hiring Test.

**Submission:** jobs@nolimit.id  
**Subject:** nolimit-ds-test-\<nama\>
