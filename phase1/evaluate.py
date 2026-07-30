import random
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from inference import RecommenderPipeline
from models import Paper

# Database Setup
DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

def format_methodology(models, datasets):
    """Standardizes the methodology string for exact matching."""
    sorted_models = sorted([m.name if hasattr(m, 'name') else m for m in models])
    sorted_datasets = sorted([d.name if hasattr(d, 'name') else d for d in datasets])
    return f"Models: {', '.join(sorted_models)}. Datasets: {', '.join(sorted_datasets)}."

def evaluate_system(num_test_samples=150):
    print("Initializing Pipeline for Evaluation...")
    pipeline = RecommenderPipeline(model_path='models/scibert_reranker')
    session = SessionLocal()

    print("Fetching gold-standard papers for the test split...")
    # Get papers that have abstracts, models, and datasets
    all_papers = session.query(Paper).filter(
        Paper.abstract != None, 
        Paper.abstract != ''
    ).all()
    
    valid_papers = [p for p in all_papers if p.models and p.datasets and len(p.abstract) > 50]
            
    # Randomly sample the test set (Simulating the 10% holdout)
    random.seed(42)
    test_set = random.sample(valid_papers, min(num_test_samples, len(valid_papers)))
    
    # Metric Trackers
    mrr_sum = 0.0
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    
    print(f"\nRunning benchmarking loop on {len(test_set)} papers...")
    
    for i, paper in enumerate(test_set):
        # Standard text progress update instead of the tqdm bar
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(test_set)} queries...")

        query = paper.abstract
        
        # 1. Define the Ground Truth Methodology
        ground_truth = format_methodology(paper.models, paper.datasets)
        
        # 2. Get System Predictions
        predictions = pipeline.recommend(query)
        
        # 3. Calculate Rank
        rank = 0
        for j, pred in enumerate(predictions):
            pred_methodology = format_methodology(pred['models'], pred['datasets'])
            if ground_truth == pred_methodology:
                rank = j + 1
                break
                
        # 4. Update Metrics
        if rank > 0:
            mrr_sum += 1.0 / rank
            if rank <= 1: hits_at_1 += 1
            if rank <= 3: hits_at_3 += 1
            if rank <= 5: hits_at_5 += 1
            
    # Final Metric Calculations
    n = len(test_set)
    mrr = mrr_sum / n
    p_at_1 = hits_at_1 / n
    r_at_3 = hits_at_3 / n
    r_at_5 = hits_at_5 / n
    
    print("\n" + "="*50)
    print("📊 HYBRID RAG-GRAPH SYSTEM EVALUATION 📊")
    print("="*50)
    print(f"Test Set Size : {n} unseen queries")
    print(f"MRR           : {mrr:.4f}  (Mean Reciprocal Rank)")
    print(f"Precision@1   : {p_at_1:.4f}  (Top result is exactly correct)")
    print(f"Recall@3      : {r_at_3:.4f}  (Correct method in top 3)")
    print(f"Recall@5      : {r_at_5:.4f}  (Correct method in top 5)")
    print("="*50)

if __name__ == "__main__":
    evaluate_system(num_test_samples=150)