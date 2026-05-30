import numpy as np
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from src.retrieval.vector_store import RegulatoryVectorStore

class HybridRetriever:
    def __init__(self, vector_store: RegulatoryVectorStore):
        self.vector_store = vector_store
        self.bm25: Optional[BM25Okapi] = None
        self.child_chunks: List[Dict[str, Any]] = []
        
        # Load local Cross-Encoder reranker
        print("Loading Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)...")
        # Lightweight (approx 80MB), runs extremely fast on CPU
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def initialize_bm25(self, chunks: List[Dict[str, Any]]):
        """Initializes the BM25 model with tokenized child chunks."""
        self.child_chunks = chunks
        
        print("Tokenizing child chunks for BM25...")
        # Clean and tokenize words (simple split and lower)
        tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in chunks]
        
        print("Building BM25 index...")
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        """Utility to tokenize text by stripping special characters and lowering."""
        return re.sub(r'[^\w\s]', '', text.lower()).split()

    def reciprocal_rank_fusion(self, dense_results: List[Dict[str, Any]], sparse_results: List[Dict[str, Any]], c: int = 60) -> List[Dict[str, Any]]:
        """Applies Reciprocal Rank Fusion (RRF) to combine dense and sparse rankings."""
        rrf_scores = {}
        
        # Helper to assign rank score
        def add_ranks(results):
            for rank, item in enumerate(results):
                # Use parent_id or child_id as key. Since we're working on child chunks, we use text as key to identify exact content matches
                key = item["text"]
                if key not in rrf_scores:
                    rrf_scores[key] = {"item": item, "score": 0.0}
                
                # RRF Rank Score calculation
                rrf_scores[key]["score"] += 1.0 / (c + (rank + 1))

        add_ranks(dense_results)
        add_ranks(sparse_results)
        
        # Sort combined results by RRF score descending
        sorted_rrf = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)
        return [x["item"] for x in sorted_rrf]

    def search(self, query: str, top_k: int = 5, dense_weight: float = 0.6) -> List[Dict[str, Any]]:
        """
        Executes a multi-stage search:
        1. Dense Retrieval (FAISS) + Sparse Retrieval (BM25)
        2. Reciprocal Rank Fusion (RRF) to merge candidate lists
        3. Cross-Encoder Rerank on top candidates to maximize Context Precision
        4. Resolve top children to parents
        """
        # --- STAGE 1: DENSE AND SPARSE SEARCH ---
        # 1. Fetch dense candidates from FAISS (fetch 20 candidates)
        dense_candidates = self.vector_store.search_children(query, k=25)
        
        # 2. Fetch sparse candidates from BM25 (fetch 20 candidates)
        sparse_candidates = []
        if self.bm25 and self.child_chunks:
            tokenized_query = self._tokenize(query)
            # Get BM25 scores
            scores = self.bm25.get_scores(tokenized_query)
            # Get top indices
            top_indices = np.argsort(scores)[::-1][:25]
            
            for rank, idx in enumerate(top_indices):
                if scores[idx] > 0.0: # Keep only positive match scores
                    chunk = self.child_chunks[idx]
                    sparse_candidates.append({
                        "text": chunk["text"],
                        "score": float(scores[idx]),
                        "metadata": chunk["metadata"]
                    })
        
        # --- STAGE 2: MERGE USING RRF ---
        combined_candidates = self.reciprocal_rank_fusion(dense_candidates, sparse_candidates)
        if not combined_candidates:
            return []
            
        # Limit rerank pool to top 15 candidates to maintain low latency on CPU
        rerank_pool = combined_candidates[:15]
        
        # --- STAGE 3: CROSS-ENCODER RERANKING ---
        print(f"Reranking {len(rerank_pool)} candidates via Cross-Encoder...")
        pairs = [[query, item["text"]] for item in rerank_pool]
        rerank_scores = self.reranker.predict(pairs)
        
        # Update scores in rerank pool
        for idx, score in enumerate(rerank_scores):
            rerank_pool[idx]["rerank_score"] = float(score)
            
        # Re-sort based on cross-encoder output (higher is better, sigmoid/logit score)
        sorted_candidates = sorted(rerank_pool, key=lambda x: x["rerank_score"], reverse=True)
        
        # Update matching scores for the vector store
        # Low distance score is expected, we invert the cross-encoder score for FAISS consistency
        for item in sorted_candidates:
            item["score"] = 1.0 - item["rerank_score"]
            
        # --- STAGE 4: RETURN HIGH-DENSITY CHILD CHUNKS ---
        # Optimization: We bypass Parent Resolution to slash token consumption.
        # We only return the dense, reranked child chunks directly to the LLM.
        
        # Return exact requested top_k items
        return sorted_candidates[:top_k]

# Import re for tokenization
import re
