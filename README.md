# Comprehensive Keyword Extractor (KeyBERT)

An advanced, end-to-end Natural Language Processing (NLP) application designed to extract semantically rich keywords and keyphrases from PDF documents. This project leverages **KeyBERT** combined with **Maximal Marginal Relevance (MMR)** to deliver highly accurate, diverse, and context-aware keyword results.

Available as both an interactive **Streamlit Web Application** and a cloud-ready **Google Colab Notebook** with local tunneling.

---

## Features

- **Semantic Extraction:** Uses state-of-the-art BERT embeddings via KeyBERT to extract contextual keywords rather than simple frequency-based terms.
- **Dynamic Optimization:** Automatically detects unique word counts to dynamically scale extraction limits (up to 200 keywords).
- **Maximal Marginal Relevance (MMR):** Integrated MMR ranking with an optimized diversity factor (`0.7`) to prevent redundant results.
- **Robust PDF Processing:** Reads and parses multi-page PDFs smoothly using `PyPDF2`.
- **Interactive UI (Streamlit):** Features an intuitive dashboard displaying results in an interactive, searchable data table alongside processing execution metrics.
- **Data Export:** Allows seamless on-the-fly generation and downloading of structured keyword reports in `.csv` format.
- **Dual Deployment Options:** Can be hosted locally/on servers via Streamlit or executed directly inside Google Colab via `localtunnel` / `ngrok Free Tier`.

---

## Architecture & Tech Stack

- **Core NLP Framework:** `keybert` (Leveraging `sentence-transformers/all-MiniLM-L6-v2`)
- **PDF Parser:** `PyPDF2`
- **User Interface:** `streamlit`
- **Data Structuring:** `pandas`
- **Tunnelling & Testing:** `localtunnel` & `pyngrok`

---

## Getting Started

### Option 1: Running Globally / Locally via Streamlit

#### 1. Clone the Repository

```bash
git clone https://github.com/Erandi-Hans/Semantic-Keyword-Explorer-BERT-Colab.git
cd Semantic-Keyword-Explorer-BERT-Colab
```
### 2. Install Dependencies

```Bash
pip install streamlit PyPDF2 keybert pandas
```

### 3. Run the Application

 ```Bash  
streamlit run app.py
```

## Option 2: Running on Google Colab (Cloud)

* If you prefer testing inside a cloud environment without setting up Python locally, open the provided .ipynb notebook file inside Google Colab.

* Run the cells to provision environment dependencies (keybert, yake, PyPDF2).

* The notebook sets up background processing using either Localtunnel or Ngrok.

* Authenticate using your Ngrok Auth token when prompted, click the secure generated free-tier URL link, and explore the running dashboard interface instantly.

## How It Works

* **Upload Document**: The user uploads a native digital PDF document via the sidebar/dashboard file uploader.

* **Text Parsing & Tokenization**: The text engine extracts string lines sequentially per page and filters standard English stop words.

* **Embedding Vector Generation**: KeyBERT converts text segments and target candidate n-grams into vectors to compute cosine similarities.

* **MMR Re-ranking**: Diversification calculations run to isolate unique, non-overlapping semantic concepts.

* **Score Verification**: Results lower than a 0.1 confidence matrix are safely omitted before rendering structured DataFrames.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
