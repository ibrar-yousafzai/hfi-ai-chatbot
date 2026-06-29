# 🚚 HFI AI Chatbot — RAG-Based Customer Assistant

**Internship Project | MFSYS Tech, Islamabad**  
**Company:** Hot Freight International (HFI)  
**Website:** https://hfi.mfsys.ca

---

## 📌 Project Overview

An AI-powered chatbot for Hot Freight International built using **Retrieval-Augmented Generation (RAG)**.  
The chatbot answers customer questions about HFI's freight, warehousing, tradeshow, and logistics services using real website content.

---

## 🧠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Embeddings | `sentence-transformers` (paraphrase-MiniLM-L3-v2) |
| Vector Search | `FAISS` |
| LLM | Mistral AI (mistral-large-latest) |
| Backend | Python + Flask |
| Frontend | HTML + CSS + JavaScript |
| Knowledge Base | HFI website content (10 pages) |

---

## 📁 Project Structure

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/ibrar-yousafzai/hfi-ai-chatbot.git
cd hfi-ai-chatbot
```

### 2. Create virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Mistral API key
Open `app/chatbot.py` and replace:
```python
MISTRAL_API_KEY = "YOUR_API_KEY_HERE"
```
Get your key from: https://console.mistral.ai

### 5. Run the app
```bash
cd app
python chatbot.py
```

### 6. Open in browser

---

## 🌐 Knowledge Base Pages

- About Us
- Transportation Services (Trucking, Rail, Ocean, Air)
- Warehouse & Distribution Services
- Tradeshow Services
- Transit Times (all US states)
- Equipment Specifications
- Get A Quote
- Shipping Forms
- Careers
- Contact Us

---

## 👨‍💻 Developer

**Intern:** Ibrar Yousafzai 
**Linkedin** www.linkedin.com/in/ibrar-yousafzai
**Company:** MFSYS Tech, Islamabad  
**Date:** June 2026

---

## 📞 HFI Contact

- **Email:** info@shiphotfreight.com  
- **Toronto:** 905-363-1865  
- **Vancouver:** 877-468-0101
