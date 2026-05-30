import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

class RegulatoryVectorStore:
    def __init__(self, cache_dir: str = "vector_cache"):
        self.cache_dir = cache_dir
        self.index_path = os.path.join(cache_dir, "faiss_index")
        self.parents_path = os.path.join(cache_dir, "parents.json")
        
        # Instantiate fast, local, low-memory embedding model (all-MiniLM-L6-v2)
        print("Loading embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"} # Keep on CPU for simplicity & portability
        )
        
        self.vector_store: Optional[FAISS] = None
        self.parents_map: Dict[str, Dict[str, Any]] = {}

    def build_index(self, chunks: List[Dict[str, Any]]):
        """Builds the FAISS vector database from child chunks and stores parent mappings."""
        os.makedirs(self.cache_dir, exist_ok=True)
        
        texts = []
        metadatas = []
        parents = {}
        
        print("Preparing chunks for FAISS...")
        for chunk in chunks:
            # We index the child text in FAISS
            texts.append(chunk["text"])
            
            # Keep all child metadata
            metadatas.append(chunk["metadata"])
            
            # Map child's parent_id to the parent document content and metadata
            parent_id = chunk["metadata"]["parent_id"]
            if parent_id not in parents:
                parents[parent_id] = {
                    "text": chunk["parent_text"],
                    "metadata": {
                        "source": chunk["metadata"]["source"],
                        "page": chunk["metadata"]["page"],
                        "category": chunk["metadata"]["category"]
                    }
                }
        
        print(f"Embedding {len(texts)} child chunks into FAISS...")
        self.vector_store = FAISS.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas
        )
        
        # Save FAISS index
        print(f"Saving FAISS index to {self.index_path}...")
        self.vector_store.save_local(self.index_path)
        
        # Save parent map
        self.parents_map = parents
        print(f"Saving parent mappings to {self.parents_path}...")
        with open(self.parents_path, "w", encoding="utf-8") as f:
            json.dump(parents, f, ensure_ascii=False, indent=2)

    def load_index(self) -> bool:
        """Loads index and parents mapping from disk if they exist."""
        if os.path.exists(self.index_path) and os.path.exists(self.parents_path):
            try:
                print("Loading FAISS index from disk...")
                self.vector_store = FAISS.load_local(
                    self.index_path, 
                    self.embeddings,
                    allow_dangerous_deserialization=True # Necessary for loading local FAISS pickling
                )
                
                print("Loading parent mappings from disk...")
                with open(self.parents_path, "r", encoding="utf-8") as f:
                    self.parents_map = json.load(f)
                return True
            except Exception as e:
                print(f"Error loading index: {e}")
                return False
        return False

    def search_children(self, query: str, k: int = 20, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Performs semantic similarity search on the child chunks, with optional category filtering."""
        if not self.vector_store:
            raise ValueError("Index not loaded or built. Please load/build index first.")
            
        # Get raw children chunks
        # We fetch more candidates (k=20) to allow for post-filtering and reranking
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        filtered_results = []
        for doc, score in results:
            meta = doc.metadata
            # Apply metadata category filtering if specified
            if category_filter and meta.get("category") != category_filter:
                continue
                
            filtered_results.append({
                "text": doc.page_content,
                "score": float(score), # Lower score is better in FAISS L2 distance
                "metadata": meta
            })
            
        return filtered_results

    def resolve_parents(self, children_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Resolves child search results back to their parent documents, deduplicating them."""
        resolved = []
        seen_parents = set()
        
        for child in children_results:
            parent_id = child["metadata"]["parent_id"]
            if parent_id in seen_parents:
                continue
                
            seen_parents.add(parent_id)
            parent_data = self.parents_map.get(parent_id)
            if parent_data:
                resolved.append({
                    "parent_id": parent_id,
                    "text": parent_data["text"],
                    "metadata": parent_data["metadata"],
                    "match_score": child["score"], # Reference matching child score
                    "matched_child_snippet": child["text"]
                })
                
        return resolved
