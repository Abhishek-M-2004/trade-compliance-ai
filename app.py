import os
import streamlit as st
from src.pipeline import TradeComplianceRAG

# Page Configuration for Premium Aesthetic
st.set_page_config(
    page_title="Logistics Regulation & INCOTERMS AI Advisor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.5px;
    }
    
    /* Global Styling tweaks */
    .stApp {
        background-color: #0A0F1D;
        color: #E2E8F0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0D1527 !important;
        border-right: 1px solid #1E293B;
    }
    
    /* Clean, premium cards for results */
    .compliance-card {
        background: rgba(17, 25, 40, 0.95);
        backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 28px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
        color: #F8FAFC !important;
        font-size: 1.05rem !important;
        line-height: 1.85 !important; /* Spaced out lines to prevent clutter */
        letter-spacing: 0.1px !important;
    }
    .compliance-card p, .compliance-card li {
        margin-bottom: 14px !important; /* Space between paragraphs/bullets */
    }
    .compliance-card * {
        color: #E2E8F0 !important;
    }
    .compliance-card strong {
        color: #60A5FA !important; /* Premium light blue highlight for bold terms and HS codes */
        font-weight: 700 !important;
    }
    .compliance-card em {
        color: #94A3B8 !important; /* Elegant slate gray for notes and explanations */
        font-style: italic !important;
    }
    .stMarkdown div p {
        color: inherit !important;
    }
    
    /* Intent badge styling */
    .intent-badge {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
        display: inline-block;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .intent-badge.hscode {
        background: linear-gradient(135deg, #10B981 0%, #047857 100%);
    }
    .intent-badge.conversational {
        background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%);
    }
    
    /* Custom headers and title gradients */
    .main-title {
        background: linear-gradient(135deg, #60A5FA 0%, #3B82F6 50%, #2563EB 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    
    .subtitle {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/airplane-take-off.png", width=70)
    st.markdown("<h2 style='margin-top:10px;'>Control Panel</h2>", unsafe_allow_html=True)
    
    st.divider()
    
    # API key setup & validation
    
    st.markdown("### LLM Provider")
    available_providers = []
    if os.getenv("OPENROUTER_API_KEY") and os.getenv("OPENROUTER_API_KEY") != "your_openrouter_api_key_here":
        available_providers.append("OpenRouter (Mistral-7B Free)")
    if os.getenv("HUGGINGFACE_API_KEY") and os.getenv("HUGGINGFACE_API_KEY") != "your_hf_api_key_here":
        available_providers.append("Hugging Face (Llama-3-8B)")
    if os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here":
        available_providers.append("Groq (Llama-3.3-70B)")
    if os.getenv("MISTRAL_API_KEY") and os.getenv("MISTRAL_API_KEY") != "your_mistral_api_key_here":
        available_providers.append("Mistral Cloud API")
    available_providers.append("Local Ollama")
    if available_providers:
        selected_provider = st.selectbox(
            "Select AI Model:",
            available_providers,
            index=0
        )
    else:
        st.error("⚠️ No API Keys found! Please add keys below.")
        selected_provider = None
    
    st.markdown("### Output Language")
    selected_language = st.selectbox(
        "Select Response Language:",
        ["English", "Hindi", "Kannada", "Spanish", "French", "Mandarin", "Arabic"],
        index=0
    )
    
    st.divider()
    
    st.markdown("### Search Settings")
    openrouter_input = st.text_input("Enter OpenRouter API Key (Preferred):", type="password")
    if openrouter_input:
        os.environ["OPENROUTER_API_KEY"] = openrouter_input
        st.rerun()
        
    hf_input = st.text_input("Enter Hugging Face API Key(s) [Comma-separated for Fallback]:", type="password")
    if hf_input:
        os.environ["HUGGINGFACE_API_KEY"] = hf_input
        st.rerun()
        
    groq_input = st.text_input("Enter Groq API Key:", type="password")
    if groq_input:
        os.environ["GROQ_API_KEY"] = groq_input
        st.rerun()
        
    mistral_input = st.text_input("Enter Mistral API Key:", type="password")
    if mistral_input:
        os.environ["MISTRAL_API_KEY"] = mistral_input
        st.rerun()

    st.divider()
    
    # Advanced Options
    st.markdown("### Settings")
    top_k = st.slider("Retrieval Context Count (Top-K Chunks)", min_value=1, max_value=4, value=2)
    
    st.divider()
    
    # Database Actions
    st.markdown("### Vector Store Operations")
    rebuild = st.button("🔄 Rebuild Vector DB Cache", help="Parses the raw PDFs and updates the index from scratch.")
    
    st.markdown("<p style='font-size: 0.8rem; color:#64748B;'>Organized PDFs are loaded from <code>Docs/Docs/</code></p>", unsafe_allow_html=True)

# ----------------- INITIALIZE RAG PIPELINE -----------------
@st.cache_resource(show_spinner=False)
def get_rag_pipeline(force_rebuild_index=False, force_ollama=False):
    rag = TradeComplianceRAG(use_ollama=force_ollama)
    with st.spinner("Initializing Vector Databases and loading models..."):
        rag.initialize(force_rebuild=force_rebuild_index)
    return rag

try:
    use_ollama = (selected_provider == "Local Ollama")
    rag_pipeline = get_rag_pipeline(force_rebuild_index=rebuild, force_ollama=use_ollama)
    if rebuild:
        st.success("Vector Database successfully updated and cached!")
except Exception as e:
    st.error(f"Failed to initialize RAG Pipeline: {e}")
    st.stop()

# ----------------- MAIN LAYOUT -----------------
st.markdown("<h1 class='main-title'>TradeCompliance AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Advanced Logistics Regulation, INCOTERMS 2020 & HS Code Knowledge Base</p>", unsafe_allow_html=True)

tabs = st.tabs(["💬 Interactive Advisor", "📂 Knowledge Base Explorer", "📜 Scenario Cheat Sheet"])

# Tab 1: Chat Interface
with tabs[0]:
    st.markdown("### Ask any Trade Compliance or Classification question:")
    
    # Session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Standard quick prompts
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📦 Under FCA, who covers the inland freight?"):
            st.session_state.current_query = "Under FCA, who pays inland freight if delivered at seller's premises vs elsewhere?"
    with col2:
        if st.button("⚙️ Classification for 3-Phase Squirrel Cage AC Motor"):
            st.session_state.current_query = "What is the HS code and customs duty rate for a squirrel cage induction motor, 3-phase type, output not exceeding 750 W?"
    with col3:
        if st.button("⚖️ Rules for importing refurbished laptops"):
            st.session_state.current_query = "What is the import policy and restrictions regarding second hand refurbished computers or desktop electronics under Paragraph 2.31 of DGFT?"

    query_input = st.chat_input("Enter your compliance query (e.g., INCOTERMS obligations, HS-Code lookup, tax exemptions...)")
    
    # Process inputs
    final_query = None
    if query_input:
        final_query = query_input
    elif "current_query" in st.session_state and st.session_state.current_query:
        final_query = st.session_state.current_query
        st.session_state.current_query = None # clear after use
        
    if final_query:
        with st.chat_message("user"):
            st.markdown(final_query)
            
        with st.chat_message("assistant"):
            with st.spinner("Analyzing regulations and retrieving contexts..."):
                try:
                    response_text, retrieved_docs, intent = rag_pipeline.query(
                        final_query, 
                        top_k=top_k, 
                        language=selected_language,
                        provider=selected_provider
                    )
                    
                    # Styled Intent Badge
                    if intent == "incoterms":
                        st.markdown("<span class='intent-badge'>📦 INCOTERMS 2020 RULE</span>", unsafe_allow_html=True)
                    elif intent == "hscode":
                        st.markdown("<span class='intent-badge hscode'>🏷️ HS-CODE & TARIFF</span>", unsafe_allow_html=True)
                    elif intent == "conversational":
                        st.markdown("<span class='intent-badge conversational'>💬 CONVERSATIONAL</span>", unsafe_allow_html=True)
                    else:
                        st.markdown("<span class='intent-badge'>⚖️ COMPLIANCE RULING</span>", unsafe_allow_html=True)
                        
                    # Primary Answer Card
                    st.markdown(f"<div class='compliance-card'>{response_text}</div>", unsafe_allow_html=True)
                    
                    # Citations
                    if retrieved_docs:
                        st.markdown("#### 📚 Exact Regulation Citations & Sources:")
                        for idx, doc in enumerate(retrieved_docs):
                            meta = doc["metadata"]
                            with st.expander(f"Source {idx+1}: {meta['source']} (Page {meta['page']}) in folder [{meta['category']}]"):
                                st.markdown(f"**Matched Segment snippet:**")
                                st.info(f"\"...{doc.get('matched_child_snippet', 'No snippet matched')}...\"")
                                st.markdown("**Full Document Page Reference Text:**")
                                st.code(doc["text"], language="markdown")
                                
                except Exception as e:
                    st.error(f"Error executing query: {e}")

# Tab 2: Database Explorer
with tabs[1]:
    st.markdown("### Document Index Explorer")
    st.markdown("The vector database currently indexes the following subfolders and documents:")
    
    if hasattr(rag_pipeline.vector_store, 'parents_map') and rag_pipeline.vector_store.parents_map:
        parents = rag_pipeline.vector_store.parents_map
        categories = {}
        for pid, pdata in parents.items():
            cat = pdata["metadata"]["category"]
            src = pdata["metadata"]["source"]
            if cat not in categories:
                categories[cat] = set()
            categories[cat].add(src)
            
        for cat, files in categories.items():
            st.markdown(f"#### 📁 {cat}")
            for f in files:
                st.markdown(f"- 📄 {f}")
    else:
        st.info("No documents are indexed. Please use the sidebar to parse them.")

# Tab 3: Scenario Cheat Sheet
with tabs[2]:
    st.markdown("### Hackathon Target Scenarios Quick Reference")
    st.markdown("""
    | Scenario Topic | Key Compliance Nuance | Applicable Regulation Reference |
    | :--- | :--- | :--- |
    | **FCA Location Parameters** | Inland freight responsibility changes based on exact physical delivery point. | INCOTERMS 2020 (FCA Article A4/B4) |
    | **EXW Disqualification** | Extremely difficult for international trade since seller has zero export clearance duties. | Customs Trade Advisory |
    | **Second-Hand Capital Goods** | Strictly restricted, requiring authorization from DGFT. | DGFT FTP 2023 Paragraph 2.31 |
    | **Refurbished MFDs vs HSE** | Importers claim MFDs as HSE to bypass BIS. Ministry rules MFDs are standard office equipment. | MeitY Guidelines / Customs Disputes |
    | **Cotton & Wool Yarn GRI** | Classification decided by weight predominance. If equal, last numerically. | GRI Rule 3(c) / Chapter 51 |
    | **Inverted Duty Credit** | Input credit can be claimed only when input tax exceeds output tax. | CGST Act Section 54(3)(ii) |
    | **EFTA-TEPA Rules of Origin** | Precise specifications defining when cargo is considered 'originating' in Norway/Switzerland. | India-EFTA TEPA Article 3 |
    """)
