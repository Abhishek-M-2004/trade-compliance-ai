from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from src.llm.generator import RegulatoryGenerator

class RegulatoryRouter:
    def __init__(self, generator: RegulatoryGenerator):
        self.generator = generator

    def classify_intent(self, query: str) -> str:
        """Classifies query intent into: incoterms, hscode, general, or conversational."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an intent routing classifier for a logistics and customs RAG search engine.\n"
                "Classify the user's query into one of these exact categories:\n"
                "- 'conversational': simple greetings, chat, or basic non-legal questions (e.g. 'hello', 'who are you', 'how does this work')\n"
                "- 'incoterms': queries regarding INCOTERMS 2020 rules, obligations, risk transfers, transport modes (e.g., 'who pays freight in FOB?', 'tell me about FCA delivery', 'EXW vs DDP')\n"
                "- 'hscode': queries looking up product classifications, HS codes, tariff rates, or GST rates (e.g., 'what is the code for AC motors', 'customs rate of digital printers', 'find HS classification for wool yarn')\n"
                "- 'general': complex trade policies, DGFT FTP 2023 import restrictions, WTO reviews, EFTA-TEPA rules, or tax credits (e.g., 'rules for importing second-hand electronics', 'what is an inverted duty structure under CGST', 'market access under TEPA')\n\n"
                "Respond with EXACTLY ONE word representing the category: 'conversational', 'incoterms', 'hscode', or 'general'. Output nothing else."
            )),
            ("user", "Query to classify: {query}")
        ])
        
        try:
            chain = prompt | self.generator.llm
            result = chain.invoke({"query": query})
            intent = result.content if hasattr(result, 'content') else str(result)
            intent = intent.strip().lower().replace("'", "").replace('"', "")
            
            # Sanity validation
            if intent in ["conversational", "incoterms", "hscode", "general"]:
                return intent
        except Exception as e:
            print(f"Error in routing classification: {e}")
            
        # Default fallback
        return "general"
