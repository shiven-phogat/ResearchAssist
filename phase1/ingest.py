import json
from tqdm import tqdm
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import Base, Paper, Task, Model, Dataset, Metric

# Connect to the Docker PostgreSQL container
DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine)

def get_or_create(session, model, **kwargs):
    """Helper to fetch an existing node or create a new one to prevent duplicates."""
    instance = session.query(model).filter_by(**kwargs).first()
    if not instance:
        instance = model(**kwargs)
        session.add(instance)
    return instance

def clean_metric_value(val):
    """Safely converts PWC metric strings (like '98.5%') to floats."""
    try:
        if isinstance(val, str):
            val = val.replace('%', '').replace(',', '')
        return float(val)
    except (ValueError, TypeError):
        return None

def ingest_knowledge_graph(filepath: str):
    session = SessionLocal()
    
    print(f"Loading merged data from {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    BATCH_SIZE = 500 
        
    for i, entry in enumerate(tqdm(data, desc="Ingesting Nodes & Edges")):
        # 1. Paper Node
        paper = get_or_create(session, Paper, id=entry['paper_url'])
        paper.title = entry.get('title', 'Unknown Title')
        paper.abstract = entry.get('abstract', '')
        
        date_str = entry.get('date', '')
        if date_str and str(date_str).lower() != 'none':
            try:
                paper.year = int(str(date_str).split('-')[0])
            except (ValueError, IndexError):
                paper.year = None

        # 2. Extract Entities and Create Edges
        for task_data in entry.get('tasks', []):
            task_name = task_data.get('task_name', 'Unknown Task')
            
            if not task_name or task_name == 'Unknown Task':
                continue

            task_node = get_or_create(session, Task, name=task_name)
            dataset_node = get_or_create(session, Dataset, name=task_data.get('dataset_name', 'Unknown Dataset'))
            model_node = get_or_create(session, Model, name=task_data.get('model_name', 'Unknown Model'))
            
            # Form Relationships
            if task_node not in paper.tasks: paper.tasks.append(task_node)
            if dataset_node not in paper.datasets: paper.datasets.append(dataset_node)
            if model_node not in paper.models: paper.models.append(model_node)
            
            # 🚨 THE FIX: Force SQLAlchemy to insert these nodes into the DB right now, 
            # so their Foreign Keys are available for the Metrics to attach to.
            session.flush() 
            
            # 3. Handle Metrics
            for metric_name, metric_value in task_data.get('metrics', {}).items():
                cleaned_val = clean_metric_value(metric_value)
                if cleaned_val is not None:
                    metric_node = Metric(
                        name=metric_name,
                        value=cleaned_val,
                        paper_id=paper.id,
                        model_name=model_node.name,
                        dataset_name=dataset_node.name
                    )
                    session.add(metric_node)
                    
        # Commit in batches
        if (i + 1) % BATCH_SIZE == 0:
            try:
                session.commit()
            except Exception as e:
                session.rollback()
                print(f"\nError commiting batch ending at index {i}: {e}")

    # Final commit for the remaining records
    try:
        session.commit()
    except Exception as e:
        session.rollback()
        print(f"\nError commiting final batch: {e}")

    session.close()
    print("\nPhase 1 Complete: Knowledge Graph successfully constructed in PostgreSQL.")

if __name__ == "__main__":
    MERGED_FILE = 'assets/merged_pwc_data.json'
    ingest_knowledge_graph(MERGED_FILE)
    