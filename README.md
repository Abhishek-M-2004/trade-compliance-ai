# ✈️ TradeCompliance AI

**Advanced Logistics Regulation, INCOTERMS 2020 & HS Code Knowledge Base**

TradeCompliance AI is a cutting-edge Retrieval-Augmented Generation (RAG) system built for the GenAI Hackathon. It acts as an expert legal advisor for international trade, capable of deeply analyzing the DGFT Handbook of Procedures, HS Code classifications, and global shipping policies.

## ✨ Key Features
- **Multi-Model Provider Architecture**: Dynamically hot-swap between LLM providers (Groq 70B, Hugging Face 8B, OpenRouter, Mistral, and local offline Ollama) directly from the UI!
- **Multilingual RAG Translation**: Query complex English legal documents and instantly generate translated answers in Hindi, Kannada, Spanish, French, Mandarin, and Arabic.
- **Failover API Routing**: Built using LangChain's `.with_fallbacks()` to guarantee 100% uptime by instantly routing around API rate limits.
- **Strict Customs Reasoning**: Heavily prompt-engineered to prevent hallucinations, strictly enforcing ITC-HS rules and Chain-of-Thought (CoT) classification.

## 🚀 Quickstart (Streamlit Community Cloud)
If you are deploying this to Streamlit Community Cloud, the app will automatically install dependencies from `requirements.txt` and build the FAISS Vector Database using the PDFs stored in the `Docs/` directory.

### Local Installation
1. Clone this repository.
2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Set up your API Keys:
   - Rename `.env.example` to `.env` (or just create a `.env` file).
   - Add your keys (e.g., `GROQ_API_KEY=gsk_...`, `HUGGINGFACE_API_KEY=hf_...`).
   - *Note: The `.env` file is completely ignored by Git for your security!*
4. Run the Streamlit Application:
   ```bash
   streamlit run app.py
   ```

## 🏗️ Architecture Stack
- **Frontend**: Streamlit
- **Backend**: LangChain
- **Vector Database**: FAISS & HuggingFaceEmbeddings (`sentence-transformers/all-mpnet-base-v2`)
- **Evaluation**: Ragas Framework (Faithfulness, Answer Relevancy, Context Precision)
