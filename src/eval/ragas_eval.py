import os
import pandas as pd
from typing import List, Dict, Any
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
from src.pipeline import TradeComplianceRAG

# Load environment
load_dotenv()

# Define the 15 Target Trade Scenario Queries & Ground Truths
TRADE_SCENARIOS = [
    {
        "question": "Under FCA, who pays inland freight if delivered at seller's premises vs elsewhere?",
        "ground_truth": (
            "Under INCOTERMS 2020 FCA, if delivery occurs at the seller's premises, the seller is responsible "
            "for loading the goods onto the buyer's carrier at their cost. If delivery occurs elsewhere (e.g. at a port or terminal), "
            "the seller is responsible for inland freight to bring the goods to that named place, but is not responsible for unloading "
            "them from their vehicle."
        )
    },
    {
        "question": "Can a seller handle export clearance under EXW rules?",
        "ground_truth": (
            "No. Under EXW (Ex Works), the seller has zero obligation to clear the goods for export. The buyer bears all "
            "costs and risks for export customs clearance. In modern compliance, EXW is highly discouraged for international shipping "
            "because the seller cannot easily obtain proof of export."
        )
    },
    {
        "question": "Can I import a second hand desktop computer under DGFT FTP 2023 without authorization?",
        "ground_truth": (
            "No. Under Paragraph 2.31 of the DGFT Foreign Trade Policy 2023, the import of 'Second Hand Capital Goods' "
            "including desktop computers, personal computers, refurbished spares, and laptops is heavily restricted. They are "
            "importable only against a specific authorization from the DGFT."
        )
    },
    {
        "question": "What is the policy for importing refurbished second-hand personal computer spares under DGFT?",
        "ground_truth": (
            "Under DGFT FTP 2023 Paragraph 2.31, refurbished spares of personal computers and laptops are classified as "
            "restricted second-hand goods, meaning they cannot be imported freely and require specific authorization and licensing from DGFT."
        )
    },
    {
        "question": "Why did customs rule against declaring Multi-Function Devices (MFDs) as Highly Specialized Equipment (HSE)?",
        "ground_truth": (
            "Customs dispute rulings (e.g. Kolkata Customs) found that importers misdeclared Multi-Function Devices (MFDs) "
            "as 'Highly Specialized Equipment' to circumvent compulsory BIS registration and DGFT authorization. However, MeitY definitions "
            "clarify that MFDs are standard office equipment intended for mass commercial use, thereby disqualifying them from HSE status."
        )
    },
    {
        "question": "Is BIS registration compulsory for second hand electronics under DGFT?",
        "ground_truth": (
            "Yes. Imports of second-hand electronic items are subject to compulsory registration under the Bureau of Indian Standards (BIS) "
            "regulations, in addition to requiring DGFT import authorization, to prevent dumping of e-waste and ensure safety."
        )
    },
    {
        "question": "How is yarn classified if it consists of 50% cotton and 50% wool under the predominance rule?",
        "ground_truth": (
            "Under the General Rules of Interpretation (GRI) and HSN guidelines, when a mixture of fibers is in equal proportion "
            "(i.e., no single fiber is predominant), the yarn must be classified in the chapter covering the fiber that occurs "
            "last in numerical order. Wool falls under Chapter 51 and Cotton under Chapter 52, so it is classified under Cotton (Chapter 52) since 52 is last."
        )
    },
    {
        "question": "If yarn has 60% wool and 40% cotton, under which Chapter is it classified?",
        "ground_truth": (
            "According to the predominance rule in the General Rules of Interpretation, the yarn is classified under Chapter 51 (Wool) "
            "because wool is the predominant fiber by weight (60%)."
        )
    },
    {
        "question": "Under what conditions can refund of accumulated input tax credit be claimed for an inverted duty structure?",
        "ground_truth": (
            "Under Section 54(3)(ii) of the CGST Act, a refund of accumulated input tax credit (ITC) can be claimed under an "
            "inverted duty structure when the rate of tax on inputs is higher than the rate of tax on output supplies, "
            "except where the output supplies are nil-rated or fully exempt."
        )
    },
    {
        "question": "How is the origin of goods determined under the TEPA agreement between India and EFTA states?",
        "ground_truth": (
            "Under the India-EFTA Trade and Economic Partnership Agreement (TEPA), the origin of goods is determined based on "
            "whether they are 'wholly obtained' in a party state, or have undergone sufficient working or processing (e.g. satisfying "
            "specific product-specific rules like value-add or change in tariff heading criteria) to be considered 'originating'."
        )
    },
    {
        "question": "What is the 8-digit ITC-HS code and basic customs duty rate for a squirrel cage induction motor, 3-phase type, output <= 750W?",
        "ground_truth": (
            "Under Chapter 85 (Electrical Machinery), a squirrel cage induction motor, 3-phase type, with output not exceeding 750 W "
            "maps to ITC-HS code 8501 51 10. The basic customs duty (BCD) is typically subject to standard electronic machinery rates (commonly 7.5% to 10%)."
        )
    },
    {
        "question": "Find the ITC-HS code and GST rate for a fractional horsepower AC motor.",
        "ground_truth": (
            "A fractional horsepower AC motor classifies under heading 8501, specifically mapping to ITC-HS code 8501 40 10. "
            "The GST rate applicable to electrical motors under the CBIC schedule is standard 18%."
        )
    },
    {
        "question": "What macroeconomic insights are provided in the WTO trade policy review for India's market access?",
        "ground_truth": (
            "The WTO Trade Policy Reviews detail India's macroeconomic landscape, tariff liberalization, bilateral agreements, "
            "trade facilitation measures, and trade barriers, helping exporters assess target market access and regulatory frameworks."
        )
    },
    {
        "question": "Does the seller bear import duty and tax under DDP?",
        "ground_truth": (
            "Yes. Under DDP (Delivered Duty Paid), the seller bears maximum obligation, including carrying out and paying for both "
            "export and import customs clearance, duties, taxes, and all transport costs to the named destination."
        )
    },
    {
        "question": "Under CIP, who is obligated to procure insurance and what clause must it comply with?",
        "ground_truth": (
            "Under CIP (Carriage and Insurance Paid To), the seller is obligated to contract for and pay the freight to the destination "
            "and also procure comprehensive marine insurance. Under INCOTERMS 2020, this insurance must comply with Institute Cargo Clauses (A) "
            "(all risks) in the buyer's name, which is a higher level of cover than required under CIF."
        )
    }
]

def run_ragas_evaluation(use_ollama: bool = False):
    print("Initializing TradeCompliance RAG pipeline...")
    rag = TradeComplianceRAG(use_ollama=use_ollama)
    rag.initialize()
    
    # 1. Generate RAG answers and collect contexts
    dataset_records = []
    print(f"\nRunning queries for {len(TRADE_SCENARIOS)} scenarios...")
    for idx, scenario in enumerate(TRADE_SCENARIOS):
        q = scenario["question"]
        gt = scenario["ground_truth"]
        
        print(f"[{idx+1}/15] Evaluating: {q}")
        response, docs, intent = rag.query(q, top_k=2)
        
        # Format contexts as list of strings for Ragas
        contexts = [doc["text"] for doc in docs]
        
        dataset_records.append({
            "question": q,
            "answer": response,
            "contexts": contexts,
            "ground_truth": gt
        })
        
    # 2. Build Ragas Dataset
    df = pd.DataFrame(dataset_records)
    dataset = Dataset.from_pandas(df)
    
    print("\nStarting RAGAS automated scoring...")
    
    # Re-map Ragas evaluators to dynamically use the active provider (Groq, Mistral, or Ollama)
    active_provider = getattr(rag.generator, "active_provider", "mistral")
    print(f"RAGAS Evaluator hooking into {active_provider.upper()} API...")
    
    if active_provider == "ollama":
        from ragas.llms import llm_factory
        ragas_llm = llm_factory("mistral", provider="ollama", base_url="http://localhost:11434")
    else:
        # ChatGroq, ChatMistralAI, and ChatHuggingFace are natively compatible with Ragas
        ragas_llm = rag.generator.llm
        
    ragas_embeddings = rag.vector_store.embeddings
        
    try:
        # Run evaluation on RAG Triad + Context Precision
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                context_precision
            ],
            llm=ragas_llm,
            embeddings=ragas_embeddings
        )
        
        print("\n================ EVALUATION COMPLETED ================")
        print(result)
        print("======================================================")
        
        # Save results to CSV
        result_df = result.to_pandas()
        result_df.to_csv("vector_cache/evaluation_results.csv", index=False)
        print("Detailed evaluation report saved to vector_cache/evaluation_results.csv")
        
        # Context Precision Check
        mean_precision = result.get("context_precision", 0.0)
        if mean_precision >= 0.75:
            print(f"🎉 SUCCESS! Mean Context Precision is {mean_precision:.2f} (Target >= 0.75 met)")
        else:
            print(f"⚠️ Mean Context Precision is {mean_precision:.2f} (Target < 0.75, consider tuning weights/chunking)")
            
    except Exception as e:
        print(f"Error during Ragas evaluation: {e}")

if __name__ == "__main__":
    # Run evaluation (defaulting to API since user has key)
    run_ragas_evaluation(use_ollama=False)
