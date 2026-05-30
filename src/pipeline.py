import os
import pickle
from typing import List, Dict, Any, Tuple
from src.ingestion.parser import RegulatoryParser
from src.retrieval.vector_store import RegulatoryVectorStore
from src.retrieval.hybrid_search import HybridRetriever
from src.llm.generator import RegulatoryGenerator
from src.llm.router import RegulatoryRouter

class TradeComplianceRAG:
    def __init__(self, docs_dir: str = "Docs/Docs", cache_dir: str = "vector_cache", use_ollama: bool = False):
        self.docs_dir = docs_dir
        self.cache_dir = cache_dir
        self.use_ollama = use_ollama
        
        # Instantiate modules
        self.parser = RegulatoryParser(docs_dir=self.docs_dir)
        self.vector_store = RegulatoryVectorStore(cache_dir=self.cache_dir)
        self.retriever = HybridRetriever(vector_store=self.vector_store)
        self.generator = RegulatoryGenerator(use_ollama=self.use_ollama)
        self.router = RegulatoryRouter(generator=self.generator)
        
        self.bm25_cache_path = os.path.join(cache_dir, "bm25.pkl")
        self.is_initialized = False

    def initialize(self, force_rebuild: bool = False):
        """Loads existing index from cache or parses PDFs from scratch if none exist."""
        # 1. Try loading FAISS and parents map from disk
        if not force_rebuild and self.vector_store.load_index():
            print("Loaded FAISS and parents from disk cache.")
            # Load BM25 model and child chunks cache
            if os.path.exists(self.bm25_cache_path):
                print("Loading BM25 retriever from disk cache...")
                with open(self.bm25_cache_path, "rb") as f:
                    self.retriever.bm25, self.retriever.child_chunks = pickle.load(f)
                self.is_initialized = True
                return
                
        # 2. Build index from scratch
        print("Disk cache not found or rebuild forced. Starting ingestion...")
        pages = self.parser.extract_all_documents()
        chunks = self.parser.chunk_documents(pages)
        
        # Build FAISS index
        self.vector_store.build_index(chunks)
        
        # Build BM25 index
        self.retriever.initialize_bm25(chunks)
        
        # Cache BM25 & child chunks to disk
        print(f"Caching BM25 index to {self.bm25_cache_path}...")
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self.bm25_cache_path, "wb") as f:
            pickle.dump((self.retriever.bm25, self.retriever.child_chunks), f)
            
        self.is_initialized = True
        print("RAG System successfully initialized!")

    def query(self, query: str, top_k: int = 3, language: str = "English", provider: str = None) -> Tuple[str, List[Dict[str, Any]], str]:
        """Runs full query pipeline: Intent -> Hybrid Retrieval -> Generation."""
        if not self.is_initialized:
            self.initialize()

        # Step 1: Semantic Intent Routing
        print(f"Classifying intent for query: '{query}'")
        intent = self.router.classify_intent(query)
        print(f"Query classified as: {intent.upper()}")
        
        # Step 2: Handle conversational queries directly (bypassing retrieval)
        if intent == "conversational":
            prompt = f"Answer the user's conversational query in a highly professional, helpful manner as a trade compliance assistant. You MUST reply entirely in {language}: {query}"
            llm = self.generator.get_llm(provider)
            response = llm.invoke(prompt)
            response_text = response.content if hasattr(response, 'content') else str(response)
            return response_text, [], intent
            
        # Step 3: Set up retrieval and category filters based on intent
        # For hscode queries, prioritize searching ONLY the ITC-HS classification documents
        # For incoterms queries, prioritize searching the Incoterms rules documents
        category_filter = None
        if intent == "hscode":
            # Direct matches for ITC-HS codes folder
            category_filter = "ITC-HS Codes"
        elif intent == "incoterms":
            category_filter = "Incoterms"
            
        # Step 4: Retrieve relevant contexts
        print(f"Executing hybrid search for: '{query}'...")
        # If we have a direct category filter, we search FAISS with filtering
        if category_filter:
            # Simple filtering
            raw_children = self.vector_store.search_children(query, k=25, category_filter=category_filter)
            # Rerank directly
            pairs = [[query, item["text"]] for item in raw_children[:15]]
            if pairs:
                scores = self.retriever.reranker.predict(pairs)
                for idx, score in enumerate(scores):
                    raw_children[idx]["rerank_score"] = float(score)
                sorted_cand = sorted(raw_children[:15], key=lambda x: x["rerank_score"], reverse=True)
                retrieved_docs = self.vector_store.resolve_parents(sorted_cand)[:top_k]
            else:
                retrieved_docs = []
        else:
            # Full open hybrid search (default)
            retrieved_docs = self.retriever.search(query, top_k=top_k)
            
        print(f"Retrieved {len(retrieved_docs)} highly relevant parent documents.")
        
        # Step 5: Generate response via LLM
        print(f"Generating response in {language} using {provider if provider else 'default'}...")
        response_text = self.generator.generate_response(query, retrieved_docs, intent, language, provider)
        
        return response_text, retrieved_docs, intent
