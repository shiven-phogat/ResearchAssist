import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from inference import RecommenderPipeline
from models import Paper, Task

# Database Setup
DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

def calculate_jaccard(truth_list, pred_list):
    """Calculates Intersection over Union (Jaccard Similarity)."""
    truth_set = set([str(x).lower().strip() for x in truth_list])
    pred_set = set([str(x).lower().strip() for x in pred_list])
    if not truth_set or not pred_set: 
        return 0.0
    return len(truth_set.intersection(pred_set)) / len(truth_set.union(pred_set))

def format_methodology(models, datasets):
    """Creates a standard string for Exact Match checks."""
    m_names = sorted([m.name if hasattr(m, 'name') else m for m in models])
    d_names = sorted([d.name if hasattr(d, 'name') else d for d in datasets])
    return f"Models: {', '.join(m_names)}. Datasets: {', '.join(d_names)}."

def evaluate_predictions(truth_elements, truth_str, predictions):
    """Calculates all 4 metrics for a single prediction set."""
    if not predictions:
        return {'exact': 0, 'jaccard': 0.0, 'recall_5': 0, 'mrr': 0.0}
    
    metrics = {'exact': 0, 'jaccard': 0.0, 'recall_5': 0, 'mrr': 0.0}
    
    # 1. Evaluate Top 1 (Jaccard & Exact Match)
    top_pred = predictions[0]
    pred_elements = top_pred['models'] + top_pred['datasets']
    pred_str = format_methodology(top_pred['models'], top_pred['datasets'])
    
    metrics['jaccard'] = calculate_jaccard(truth_elements, pred_elements)
    if truth_str == pred_str:
        metrics['exact'] = 1
        
    # 2. Evaluate Top 5 (Recall@5 & MRR)
    for rank, pred in enumerate(predictions[:5]):
        p_str = format_methodology(pred['models'], pred['datasets'])
        if p_str == truth_str:
            metrics['recall_5'] = 1
            metrics['mrr'] = 1.0 / (rank + 1)
            break # Stop at highest rank
            
    return metrics

def plot_comprehensive_benchmarks(data):
    """Generates the grouped bar chart."""
    labels = list(data.keys())
    exact_match = [data[label]['Exact Match'] for label in labels]
    jaccard = [data[label]['Jaccard'] for label in labels]
    recall_5 = [data[label]['Recall@5'] for label in labels]
    mrr = [data[label]['MRR'] for label in labels]

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.bar(x - 1.5*width, exact_match, width, label='Exact Match (R@1)', color='#ef4444')
    ax.bar(x - 0.5*width, jaccard, width, label='Jaccard Similarity', color='#3b82f6')
    ax.bar(x + 0.5*width, recall_5, width, label='Recall@5', color='#10b981')
    ax.bar(x + 1.5*width, mrr, width, label='MRR', color='#f59e0b')

    ax.set_ylabel('Score (0.0 to 1.0)')
    ax.set_title('Comprehensive Ablation Study: Final Architecture Benchmarks', pad=20, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(loc='upper right')
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('comprehensive_ablation.png', dpi=300)
    print("\n✅ Comprehensive Chart saved to comprehensive_ablation.png")

def evaluate_all_architectures(num_test_samples=150):
    print("Loading Models & Pipelines (This takes a moment)...")
    session = SessionLocal()
    
    pipeline_standard = RecommenderPipeline(model_path='models/scibert_reranker')
    pipeline_gan = RecommenderPipeline(model_path='models/scibert_gan_reranker')
    specter_model = SentenceTransformer('allenai-specter')
    
    print("Fetching valid papers from Knowledge Graph...")
    all_papers = session.query(Paper).filter(Paper.abstract != None).all()
    valid_papers = [p for p in all_papers if p.models and p.datasets and len(p.abstract) > 50]
    all_tasks = session.query(Task).all()
            
    random.seed(42)
    test_set = random.sample(valid_papers, min(num_test_samples, len(valid_papers)))
    
    # --- THE FIX: Pre-embed ALL valid papers for a complete search space ---
    print(f"Pre-computing vectors for all {len(valid_papers)} papers (This ensures a fair baseline)...")
    all_abstracts = [p.abstract for p in valid_papers]
    all_embeddings = specter_model.encode(all_abstracts, batch_size=32, convert_to_tensor=True, show_progress_bar=True)
    
    results = {
        'Pure Graph\n(Baseline)': {'exact': [], 'jaccard': [], 'r5': [], 'mrr': []},
        'Pure Vector RAG\n(Baseline)': {'exact': [], 'jaccard': [], 'r5': [], 'mrr': []},
        'Standard Hybrid': {'exact': [], 'jaccard': [], 'r5': [], 'mrr': []},
        'GAN-Augmented\nHybrid': {'exact': [], 'jaccard': [], 'r5': [], 'mrr': []}
    }
    
    print(f"\nBenchmarking {len(test_set)} papers across 4 architectures...")
    
    for i, paper in enumerate(tqdm(test_set, desc="Evaluating Queries")):
        query = paper.abstract
        truth_elements = [m.name for m in paper.models] + [d.name for d in paper.datasets]
        truth_str = format_methodology(paper.models, paper.datasets)
        
        # ----------------------------------------------------
        # 1. PURE GRAPH BASELINE (Keyword Extraction + Graph)
        # ----------------------------------------------------
        pg_preds = []
        matching_tasks = [t for t in all_tasks if str(t.name).lower() in query.lower()]
        if matching_tasks:
            pg_candidates = {}
            for task in matching_tasks[:2]:
                for linked_paper in task.papers:
                    if linked_paper.models and linked_paper.datasets:
                        m_str = format_methodology(linked_paper.models, linked_paper.datasets)
                        pg_candidates[m_str] = pg_candidates.get(m_str, 0) + 1
            
            sorted_pg = sorted(pg_candidates.items(), key=lambda x: x[1], reverse=True)[:5]
            for m_str, count in sorted_pg:
                pg_preds.append({
                    'models': [m.strip() for m in m_str.split('Models: ')[1].split('. Datasets: ')[0].split(',') if m.strip()],
                    'datasets': [d.strip() for d in m_str.split('Datasets: ')[1].replace('.', '').split(',') if d.strip()]
                })
        
        m_pg = evaluate_predictions(truth_elements, truth_str, pg_preds)
        results['Pure Graph\n(Baseline)']['exact'].append(m_pg['exact'])
        results['Pure Graph\n(Baseline)']['jaccard'].append(m_pg['jaccard'])
        results['Pure Graph\n(Baseline)']['r5'].append(m_pg['recall_5'])
        results['Pure Graph\n(Baseline)']['mrr'].append(m_pg['mrr'])

        # ----------------------------------------------------
        # 2. PURE VECTOR BASELINE (Abstract vs Abstract FAISS)
        # ----------------------------------------------------
        q_emb = specter_model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(q_emb, all_embeddings)[0]
        
        # Get top 6 to ensure we have 5 valid candidates after filtering out the query paper itself
        top_indices = torch.topk(cos_scores, k=6).indices.tolist()
        
        pv_preds = []
        for idx in top_indices:
            similar_paper = valid_papers[idx]
            
            # THE FIX: Skip the exact same paper we are querying
            if similar_paper.id == paper.id:
                continue
                
            pv_preds.append({
                'models': [m.name for m in similar_paper.models],
                'datasets': [d.name for d in similar_paper.datasets]
            })
            
            if len(pv_preds) == 5:
                break
            
        m_pv = evaluate_predictions(truth_elements, truth_str, pv_preds)
        results['Pure Vector RAG\n(Baseline)']['exact'].append(m_pv['exact'])
        results['Pure Vector RAG\n(Baseline)']['jaccard'].append(m_pv['jaccard'])
        results['Pure Vector RAG\n(Baseline)']['r5'].append(m_pv['recall_5'])
        results['Pure Vector RAG\n(Baseline)']['mrr'].append(m_pv['mrr'])

        # ----------------------------------------------------
        # 3. STANDARD HYBRID
        # ----------------------------------------------------
        preds_std = pipeline_standard.recommend(query)
        m_std = evaluate_predictions(truth_elements, truth_str, preds_std)
        results['Standard Hybrid']['exact'].append(m_std['exact'])
        results['Standard Hybrid']['jaccard'].append(m_std['jaccard'])
        results['Standard Hybrid']['r5'].append(m_std['recall_5'])
        results['Standard Hybrid']['mrr'].append(m_std['mrr'])

        # ----------------------------------------------------
        # 4. GAN-AUGMENTED HYBRID
        # ----------------------------------------------------
        preds_gan = pipeline_gan.recommend(query)
        m_gan = evaluate_predictions(truth_elements, truth_str, preds_gan)
        results['GAN-Augmented\nHybrid']['exact'].append(m_gan['exact'])
        results['GAN-Augmented\nHybrid']['jaccard'].append(m_gan['jaccard'])
        results['GAN-Augmented\nHybrid']['r5'].append(m_gan['recall_5'])
        results['GAN-Augmented\nHybrid']['mrr'].append(m_gan['mrr'])

    # Compile Final Averages
    final_data = {}
    for arch, metrics in results.items():
        final_data[arch] = {
            'Exact Match': np.mean(metrics['exact']),
            'Jaccard': np.mean(metrics['jaccard']),
            'Recall@5': np.mean(metrics['r5']),
            'MRR': np.mean(metrics['mrr'])
        }
        
    print("\n" + "="*50)
    print("🏆 FINAL COMPUTED METRICS 🏆")
    print("="*50)
    for arch, scores in final_data.items():
        print(f"--- {arch.replace(chr(10), ' ')} ---")
        print(f"Exact Match : {scores['Exact Match']:.4f}")
        print(f"Mean Jaccard: {scores['Jaccard']:.4f}")
        print(f"Recall@5    : {scores['Recall@5']:.4f}")
        print(f"MRR         : {scores['MRR']:.4f}\n")
        
    plot_comprehensive_benchmarks(final_data)

if __name__ == "__main__":
    evaluate_all_architectures()