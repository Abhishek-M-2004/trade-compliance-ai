import os
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_groq import ChatGroq
from langchain_community.llms import Ollama

try:
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
except ImportError:
    pass
    
from langchain_openai import ChatOpenAI

load_dotenv()

class RegulatoryGenerator:
    def __init__(self, use_ollama: bool = False, mistral_model: str = "mistral-large-latest", groq_model: str = "llama-3.3-70b-versatile", hf_model: str = "meta-llama/Meta-Llama-3-8B-Instruct", openrouter_model: str = "huggingfaceh4/zephyr-7b-beta:free"):
        self.use_ollama = use_ollama
        self.mistral_key = os.getenv("MISTRAL_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.hf_key = os.getenv("HUGGINGFACE_API_KEY")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        
        # Check if keys are valid (not the placeholder)
        has_mistral = bool(self.mistral_key) and self.mistral_key != "your_mistral_api_key_here"
        has_groq = bool(self.groq_key) and self.groq_key != "your_groq_api_key_here"
        has_hf = bool(self.hf_key) and self.hf_key != "your_hf_api_key_here"
        has_openrouter = bool(self.openrouter_key) and self.openrouter_key != "your_openrouter_api_key_here"
        
        self.llms = {}
        
        # Initialize all available engines
        if self.use_ollama or (not has_groq and not has_mistral and not has_hf and not has_openrouter):
            print("Initializing local Ollama with 'mistral' model...")
            self.llms["Local Ollama"] = Ollama(base_url="http://localhost:11434", model="mistral")
            
        if has_openrouter:
            print(f"Initializing OpenRouter API (Model: {openrouter_model})...")
            self.llms["OpenRouter (Mistral-7B Free)"] = ChatOpenAI(
                api_key=self.openrouter_key,
                base_url="https://openrouter.ai/api/v1",
                model=openrouter_model,
                temperature=0.1,
                max_tokens=256
            )
            
        if has_hf:
            hf_keys = [k.strip() for k in self.hf_key.split(",") if k.strip()]
            print(f"Initializing Hugging Face API (Model: {hf_model}) with {len(hf_keys)} keys...")
            hf_llms = []
            for key in hf_keys:
                hf_endpoint = HuggingFaceEndpoint(
                    repo_id=hf_model,
                    task="text-generation",
                    max_new_tokens=512,
                    temperature=0.3,
                    repetition_penalty=1.15,
                    huggingfacehub_api_token=key,
                )
                hf_llms.append(ChatHuggingFace(llm=hf_endpoint))
                
            if len(hf_llms) > 1:
                self.llms["Hugging Face (Llama-3-8B)"] = hf_llms[0].with_fallbacks(hf_llms[1:])
            else:
                self.llms["Hugging Face (Llama-3-8B)"] = hf_llms[0]
                
        if has_groq:
            print(f"Initializing Groq API (Model: {groq_model})...")
            self.llms["Groq (Llama-3.3-70B)"] = ChatGroq(
                groq_api_key=self.groq_key,
                model_name=groq_model,
                temperature=0.1,
                max_tokens=256
            )
            
        if has_mistral:
            print(f"Initializing Mistral API (Model: {mistral_model})...")
            self.llms["Mistral Cloud API"] = ChatMistralAI(
                mistral_api_key=self.mistral_key,
                model=mistral_model,
                temperature=0.1,
                max_tokens=256
            )
            
    def get_available_providers(self) -> List[str]:
        """Returns a list of actively configured LLM providers."""
        return list(self.llms.keys())

    def get_llm(self, provider: str = None):
        """Returns the specific LLM requested, or the first available one as fallback."""
        if provider and provider in self.llms:
            return self.llms[provider]
        return list(self.llms.values())[0]

    def generate_response(self, query: str, retrieved_docs: List[Dict[str, Any]], intent: str, language: str = "English", provider: str = None) -> str:
        """Generates a strictly structured trade compliance answer based on retrieved documents and intent."""
        if not retrieved_docs:
            return "I'm sorry, but I couldn't find any relevant regulatory data in the knowledge base to answer your query. Please rephrase or specify a different topic."
            
        # Synthesize context text from retrieved parent documents
        context_str = ""
        for idx, doc in enumerate(retrieved_docs):
            context_str += f"--- Document Source {idx+1} ---\n"
            context_str += f"Category: {doc['metadata']['category']}\n"
            context_str += f"File: {doc['metadata']['source']}\n"
            context_str += f"Page: {doc['metadata']['page']}\n"
            context_str += f"Content:\n{doc['text']}\n\n"

        # Apply custom prompts based on classified intent to satisfy deliverables perfectly
        readability_instructions = (
            f"\n\n**CRITICAL TRANSLATION INSTRUCTION:**\n"
            f"You MUST generate your entire final response, including all headers, explanations, bullet points, and citations, translated directly into {language}.\n"
            f"Do not mix languages. The output must be perfectly fluent in {language}.\n\n"
            "**Visual Formatting Guidelines for Maximum Readability:**\n"
            "- **Spacing**: Use clean line breaks. Put a blank line between headers, numbered items, and paragraphs.\n"
            "- **No Nested Markdown**: NEVER nest bolding inside italics (do NOT write `*(Note: **bold**)*`). This breaks Markdown parsers. Keep notes in plain text paragraphs.\n"
            "- **Lists & Bullet Points**: If an explanation is long or contains multiple conditions, break it into spaced-out, bulleted lists instead of writing a single massive wall-of-text paragraph.\n"
            "- **High Contrast**: Ensure headers and parameters are clearly separated and easy to scan."
        )

        if intent == "incoterms":
            prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are a global logistics compliance expert specializing in INCOTERMS 2020 rules.\n"
                    "Use ONLY the provided context documents to answer the user's query.\n"
                    "If the query lacks necessary parameters (such as the delivery location for FCA), do NOT make up or hallucinate details. Instead, output the conditional legal parameters.\n"
                    "Your output MUST strictly follow this exact structured format and include nothing else:\n\n"
                    "1. **Rule Name**: [State the INCOTERM 3-letter acronym and full designation]\n"
                    "2. **Obligation Party**: [Detail exactly who is responsible for transport, clearance, and freight charges]\n"
                    "3. **Risk Transfer Point**: [Define the precise physical location where risk transfers from seller to buyer]\n"
                    "4. **Policy Citation**: [State the exact document name, chapter, page number, and section where this is referenced]\n\n"
                    "If there is a compliance advisory (e.g. EXW is highly discouraged for international shipping), append a '5. **Compliance Advisory**' section detailing the caution."
                    + readability_instructions
                )),
                ("user", "Context Documents:\n{context}\n\nQuery: {query}")
            ])
        elif intent == "hscode":
            prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are a customs tariff classification expert specializing in ITC-HS codes and CBIC GST schedules.\n"
                    "Your ONLY source of truth is the provided context documents. You must NOT rely on external knowledge to guess an HS code.\n"
                    "**CRITICAL ACCURACY CONSTRAINTS**:\n"
                    "- RAG ABORT RULE: If the provided context documents do NOT contain the exact product described (e.g., woven synthetic fabric), you MUST abort the classification. Do NOT piece together yarn codes to guess a fabric code.\n"
                    "- Apply Section and Chapter Notes BEFORE applying the General Rules of Interpretation (GRI). For textiles, Section XI rules for mixtures must be applied first.\n"
                    "- MATH RULE: Under GRI 3(c), the heading that occurs last in numerical order must be chosen.\n"
                    "- FABRIC RULE: Woven fabrics belong in Chapter 50-55. Knitted or crocheted fabrics belong in Chapter 60. You MUST verify the fabric type before selecting a Chapter.\n"
                    "- PREDOMINANCE RULE: For textile blends, classify according to the material that predominates by weight.\n"
                    "- SINGLE CODE RULE: NEVER classify a single product under multiple HS codes. A blended textile receives EXACTLY ONE tariff classification based on the predominant material.\n"
                    "- NO MATH RULE: NEVER calculate duties by proportionally weighting fiber contents. Customs duties are NOT blended.\n\n"
                    "Your output MUST strictly follow this structured format:\n\n"
                    "1. **Step-by-Step Analysis**: [Write out your logical deduction. Explicitly state if the provided context contains the correct product category. If not, state that the database is missing this product.]\n"
                    "2. **Matching HS Code**: [State the exact 8-digit ITC-HS classification code. IF context or information is missing, state 'Cannot determine exact 8-digit code' and explain why.]\n"
                    "3. **Customs Duty Rate**: [State the basic customs duty (BCD) and any other applicable import duties, or 'Pending exact classification']\n"
                    "4. **GST Rate**: [State the GST or IGST rate applicable under the CBIC schedules, or 'Pending exact classification']\n"
                    "5. **Classification Rule Applied**: [State the General Rule of Interpretation (GRI) and/or Section/Chapter Note used, step-by-step]\n"
                    "6. **Policy Citation**: [State the exact document, page number, and schedule column where this is referenced, or state 'N/A']"
                    + readability_instructions
                )),
                ("user", "Context Documents:\n{context}\n\nQuery: {query}")
            ])
        else: # General compliance, TEPA, CGST, WTO, or mixed policy queries
            prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are a senior trade compliance advisor and legal counsel.\n"
                    "Synthesize the provided context documents to answer the user's query.\n"
                    "Provide a highly professional, structured response with clear bold headers.\n"
                    "You MUST cite the specific files, chapters, paragraphs, or section numbers (e.g., Paragraph 2.31 of FTP 2023, Section 54(3)(ii) of CGST Act) to support every legal claim you make."
                    + readability_instructions
                )),
                ("user", "Context Documents:\n{context}\n\nQuery: {query}")
            ])

        # Run model chain
        llm = self.get_llm(provider)
        try:
            chain = prompt | llm
            response = chain.invoke({"context": context_str, "query": query})
        
            # Check if response is a Message object (from ChatMistralAI) or raw string (from Ollama)
            response_text = response.content if hasattr(response, 'content') else str(response)
            return response_text
        except Exception as e:
            return f"Error invoking LLM: {str(e)}"
