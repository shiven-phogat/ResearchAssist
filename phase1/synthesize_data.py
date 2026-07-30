import json
import random
from tqdm import tqdm
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import Paper, Task

# Connect to the PostgreSQL database
DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

def synthesize_training_data(output_path='assets/reranker_train_data.json'):
    session = SessionLocal()
    print("Fetching papers with valid abstracts...")
    # Get papers that actually have an abstract to use as a query
    papers = session.query(Paper).filter(Paper.abstract != None, Paper.abstract != '').all()

    # Group papers by task to make Hard Negative Mining fast
    task_to_papers = {}
    for p in papers:
        for t in p.tasks:
            if t.name not in task_to_papers:
                task_to_papers[t.name] = []
            task_to_papers[t.name].append(p)

    training_samples = []

    print(f"Synthesizing positive and negative pairs for {len(papers)} papers...")
    for paper in tqdm(papers):
        # We need a reasonably sized abstract to act as a good query
        if len(paper.abstract) < 50:
            continue

        # 1. Build Positive Candidate String (y=1)
        models = [m.name for m in paper.models]
        datasets = [d.name for d in paper.datasets]

        # Skip if the paper has no methodology data
        if not models or not datasets:
            continue 

        pos_candidate = f"Models: {', '.join(models)}. Datasets: {', '.join(datasets)}."

        training_samples.append({
            "query": paper.abstract,
            "candidate": pos_candidate,
            "label": 1 # Positive match
        })

        # 2. Hard Negative Mining (y=0)
        # Find a methodology used for the SAME task, but in a DIFFERENT paper
        if paper.tasks:
            task_name = paper.tasks[0].name
            
            # Ensure there is at least one other paper in this task category
            if len(task_to_papers[task_name]) > 1:
                negative_paper = random.choice(task_to_papers[task_name])
                
                # Make sure we didn't randomly select the exact same paper
                attempts = 0
                while negative_paper.id == paper.id and attempts < 5:
                    negative_paper = random.choice(task_to_papers[task_name])
                    attempts += 1

                if negative_paper.id != paper.id:
                    neg_models = [m.name for m in negative_paper.models]
                    neg_datasets = [d.name for d in negative_paper.datasets]

                    if neg_models and neg_datasets:
                        neg_candidate = f"Models: {', '.join(neg_models)}. Datasets: {', '.join(neg_datasets)}."

                        # Ensure the negative candidate is actually textually different
                        if neg_candidate != pos_candidate:
                            training_samples.append({
                                "query": paper.abstract,
                                "candidate": neg_candidate,
                                "label": 0 # Negative match
                            })

    session.close()

    print(f"\nGenerated {len(training_samples)} training pairs.")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(training_samples, f, indent=2)
    print(f"Training dataset saved to {output_path}")

if __name__ == "__main__":
    # Set a seed for reproducible negative sampling
    random.seed(42)
    synthesize_training_data()