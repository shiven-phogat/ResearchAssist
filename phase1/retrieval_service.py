import faiss
import pickle
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sentence_transformers import SentenceTransformer
from models import Paper, Task, Model, Dataset, Metric

DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

class CandidateRetriever:
    def __init__(self, index_path='assets/task_vectors.index', map_path='assets/task_mapping.pkl'):
        print("Initializing Candidate Retriever Service...")
        self.model = SentenceTransformer('sentence-transformers/allenai-specter')
        self.index = faiss.read_index(index_path)
        self.session = SessionLocal()
        
        with open(map_path, 'rb') as f:
            self.task_mapping = pickle.load(f)

    def search_anchor_tasks(self, query: str, top_k: int = 3):
        query_vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        distances, indices = self.index.search(query_vector, top_k)
        
        anchor_tasks = []
        for i in range(top_k):
            task_idx = indices[0][i]
            if task_idx != -1: 
                anchor_tasks.append({
                    "task": self.task_mapping[task_idx],
                    "similarity": float(distances[0][i])
                })
        return anchor_tasks

    def expand_context(self, anchor_task_names: list):
        results = {"models": set(), "datasets": set(), "metrics": set()}
        
        # Traverse: Task -> Papers
        papers = self.session.query(Paper).filter(
            Paper.tasks.any(Task.name.in_(anchor_task_names))
        ).all()
        
        for paper in papers:
            for model in paper.models:
                results["models"].add(model.name)
            for dataset in paper.datasets:
                results["datasets"].add(dataset.name)
                
        metrics = self.session.query(Metric).filter(
            Metric.paper_id.in_([p.id for p in papers])
        ).all()
        
        for metric in metrics:
            results["metrics"].add(metric.name)

        return {k: list(v) for k, v in results.items()}

    def get_candidates(self, query: str, top_k_tasks: int = 3):
        anchors = self.search_anchor_tasks(query, top_k=top_k_tasks)
        task_names = [a['task'] for a in anchors]
        context = self.expand_context(task_names)
        
        return {
            "query": query,
            "anchor_tasks": anchors,
            "candidate_methodologies": context
        }

if __name__ == "__main__":
    retriever = CandidateRetriever()
    test_query = "We propose a novel framework for detecting anomalies in multivariate time series data using deep learning."
    
    print(f"\nProcessing Query: '{test_query}'")
    results = retriever.get_candidates(test_query, top_k_tasks=2)
    
    print("\n--- Anchor Tasks Identified ---")
    for task in results['anchor_tasks']:
        print(f"- {task['task']} (Score: {task['similarity']:.4f})")
        
    print("\n--- Candidate Methodologies Discovered ---")
    print(f"Models ({len(results['candidate_methodologies']['models'])}): {results['candidate_methodologies']['models'][:5]}...")
    print(f"Datasets ({len(results['candidate_methodologies']['datasets'])}): {results['candidate_methodologies']['datasets'][:5]}...")
    print(f"Metrics ({len(results['candidate_methodologies']['metrics'])}): {results['candidate_methodologies']['metrics'][:5]}...")