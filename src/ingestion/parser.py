import os
import pdfplumber
import re
from typing import List, Dict, Any

class RegulatoryParser:
    def __init__(self, docs_dir: str):
        self.docs_dir = docs_dir

    def format_table_as_markdown(self, table: List[List[str]]) -> str:
        """Converts a list of rows (extracted table) into a clean Markdown table."""
        if not table or not any(table):
            return ""
        
        # Clean none values and strip whitespace
        cleaned_table = []
        for row in table:
            if not row:
                continue
            cleaned_row = [str(cell).replace('\n', ' ').strip() if cell is not None else "" for cell in row]
            if any(cleaned_row): # Keep only rows that have at least one non-empty cell
                cleaned_table.append(cleaned_row)
        
        if not cleaned_table:
            return ""

        # Determine header and rows
        header = cleaned_table[0]
        rows = cleaned_table[1:] if len(cleaned_table) > 1 else []

        markdown = "\n| " + " | ".join(header) + " |\n"
        markdown += "| " + " | ".join(["---"] * len(header)) + " |\n"
        
        for row in rows:
            # Ensure row has same number of elements as header
            if len(row) < len(header):
                row = row + [""] * (len(header) - len(row))
            elif len(row) > len(header):
                row = row[:len(header)]
            markdown += "| " + " | ".join(row) + " |\n"
        
        return markdown + "\n"

    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Parses a PDF file page by page, extracting structured text and tables."""
        pages_content = []
        print(f"Parsing PDF: {os.path.basename(pdf_path)}")
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text() or ""
                    
                    # Extract tables on the page
                    tables = page.extract_tables()
                    table_markdown = ""
                    for table in tables:
                        table_markdown += self.format_table_as_markdown(table)
                    
                    # Synthesize text and tables
                    full_content = ""
                    if page_text.strip():
                        full_content += page_text + "\n"
                    if table_markdown.strip():
                        full_content += "### Extracted Tabular Data:\n" + table_markdown
                        
                    if full_content.strip():
                        pages_content.append({
                            "content": full_content,
                            "page_number": i + 1,
                            "source_file": os.path.basename(pdf_path)
                        })
        except Exception as e:
            print(f"Error parsing {pdf_path}: {e}")
            
        return pages_content

    def extract_all_documents(self) -> List[Dict[str, Any]]:
        """Walks through the nested folder structure and extracts all PDFs."""
        all_pages = []
        
        # Walk through target directory
        for root, _, files in os.walk(self.docs_dir):
            for file in files:
                if file.lower().endswith(".pdf"):
                    pdf_path = os.path.join(root, file)
                    # Determine category from folder name
                    category = os.path.basename(root)
                    
                    pages = self.parse_pdf(pdf_path)
                    for p in pages:
                        p["category"] = category
                        all_pages.append(p)
                        
        print(f"Extraction completed! Total pages extracted: {len(all_pages)}")
        return all_pages

    def chunk_documents(self, pages: List[Dict[str, Any]], child_size: int = 400, child_overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Splits pages into Parent and Child documents.
        Each parent represents a full page or major section (~1500 chars).
        Each child represents a concentrated semantic snippet (~400 chars) mapping back to parent.
        """
        chunks = []
        
        for page in pages:
            text = page["content"]
            source = page["source_file"]
            page_num = page["page_number"]
            category = page["category"]
            
            # Parent is the full page (perfect for legal context retention)
            parent_id = f"{source}_page_{page_num}"
            parent_doc = {
                "id": parent_id,
                "text": text,
                "metadata": {
                    "source": source,
                    "page": page_num,
                    "category": category,
                    "doc_type": "parent"
                }
            }
            
            # Create concentrated children chunks for precise semantic matching
            words = text.split()
            child_chunks = []
            
            # Simple word-based sliding window for children chunking
            window_size = child_size // 5 # approx 5 chars per word
            overlap_size = child_overlap // 5
            
            if len(words) <= window_size:
                child_chunks.append(" ".join(words))
            else:
                for i in range(0, len(words), window_size - overlap_size):
                    chunk_words = words[i:i + window_size]
                    if len(chunk_words) > 10: # Avoid tiny tail chunks
                        child_chunks.append(" ".join(chunk_words))
            
            for j, child_text in enumerate(child_chunks):
                chunks.append({
                    "id": f"{parent_id}_child_{j}",
                    "text": child_text,
                    "metadata": {
                        "source": source,
                        "page": page_num,
                        "category": category,
                        "parent_id": parent_id,
                        "doc_type": "child",
                        # Pre-append context to child chunk to avoid loss of context in vector space
                        "summary": f"Context: {category} | File: {source} | Page: {page_num}\nContent: {child_text[:200]}..."
                    },
                    "parent_text": text # Reference to full parent text
                })
                
        print(f"Chunking completed! Generated {len(chunks)} child chunks.")
        return chunks
