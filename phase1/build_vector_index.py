import faiss
import pickle
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sentence_transformers import SentenceTransformer
from models import Task

DATABASE_URL = "postgresql://recsys_user:securepassword@localhost:5432/recsys_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

def build_task_index():
    print("Loading SciBERT model...")
    model = SentenceTransformer('sentence-transformers/allenai-specter')
    
    session = SessionLocal()
    tasks = session.query(Task).all()
    task_names = [task.name for task in tasks]
    session.close()

    if not task_names:
        print("❌ Error: No tasks found in the database. Ensure Phase 1 ran successfully.")
        return

    print(f"Generating 768-D embeddings for {len(task_names)} tasks...")
    # Generate embeddings and normalize them for Cosine Similarity
    embeddings = model.encode(task_names, convert_to_numpy=True, normalize_embeddings=True)

    print("Building FAISS Index...")
    dimension = embeddings.shape[1] 
    index = faiss.IndexFlatIP(dimension) 
    index.add(embeddings)

    # Save the index and the mapping of FAISS ID -> Task Name
    faiss.write_index(index, 'assets/task_vectors.index')
    with open('assets/task_mapping.pkl', 'wb') as f:
        pickle.dump(task_names, f)
        
    print("✅ Vector index successfully built and saved to assets/!")

if __name__ == "__main__":
    build_task_index()