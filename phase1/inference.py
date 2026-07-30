import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from retrieval_service import CandidateRetriever  # Imports your Phase 2 script
from models import Paper, Task

# Database Setup
DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

class RecommenderPipeline:
    def __init__(self, model_path='models/scibert_reranker'):
        print("1. Initializing Phase 2 Retriever...")
        self.retriever = CandidateRetriever()
        
        print(f"2. Loading Phase 3 Fine-Tuned Model from {model_path}...")
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval() # Set to evaluation mode
        
        self.session = SessionLocal()

    def get_candidate_methodologies(self, anchor_tasks):
        """Fetches distinct methodology combinations used in papers for the given tasks."""
        task_names = [t['task'] for t in anchor_tasks]
        
        # Find papers solving these tasks
        papers = self.session.query(Paper).filter(
            Paper.tasks.any(Task.name.in_(task_names))
        ).limit(50).all() # Limit to top 50 papers to keep inference fast
        
        candidates = []
        seen_combos = set()
        
        for paper in papers:
            models = [m.name for m in paper.models]
            datasets = [d.name for d in paper.datasets]
            
            if models and datasets:
                # Format exactly how the model saw it during training
                combo_str = f"Models: {', '.join(models)}. Datasets: {', '.join(datasets)}."
                
                if combo_str not in seen_combos:
                    seen_combos.add(combo_str)
                    candidates.append({
                        "paper_title": paper.title,
                        "methodology_text": combo_str,
                        "models": models,
                        "datasets": datasets
                    })
                    
        return candidates

    def rank_candidates(self, query, candidates):
        """Passes the query and candidates through the Cross-Encoder."""
        if not candidates:
            return []

        # Prepare inputs for the Cross-Encoder
        queries = [query] * len(candidates)
        methodology_texts = [c['methodology_text'] for c in candidates]
        
        # Tokenize pairs
        encodings = self.tokenizer(
            queries, 
            methodology_texts, 
            padding=True, 
            truncation=True, 
            max_length=512, 
            return_tensors="pt"
        ).to(self.device)

        # Run Inference
        with torch.no_grad():
            outputs = self.model(**encodings)
            # Get the probability of Class 1 (Relevant)
            probabilities = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().tolist()

        # Attach scores and sort
        for i, candidate in enumerate(candidates):
            candidate['relevance_score'] = probabilities[i]
            
        # Sort descending by score
        ranked = sorted(candidates, key=lambda x: x['relevance_score'], reverse=True)
        return ranked

    def recommend(self, query):
        # print(f"\n[QUERY]: {query}")
        
        anchor_tasks = self.retriever.search_anchor_tasks(query, top_k=2)
        # print(f"[RETRIEVED TASKS]: {[t['task'] for t in anchor_tasks]}")
        
        candidates = self.get_candidate_methodologies(anchor_tasks)
        # print(f"[CANDIDATES FOUND]: {len(candidates)} unique methodologies.")
        
        ranked_results = self.rank_candidates(query, candidates)
        return ranked_results

if __name__ == "__main__":
    pipeline = RecommenderPipeline()
    
    test_query = "We propose a novel framework for detecting anomalies in multivariate time series data using deep learning."
    results = pipeline.recommend(test_query)
    
    print("\n" + "="*50)
    print("🏆 TOP 3 RECOMMENDED METHODOLOGIES 🏆")
    print("="*50)
    
    for i, res in enumerate(results[:3]):
        print(f"\nRank {i+1} (Confidence: {res['relevance_score']:.2%})")
        print(f"Models   : {', '.join(res['models'])}")
        print(f"Datasets : {', '.join(res['datasets'])}")
        print(f"Source   : {res['paper_title']}")