from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn

# Import the pipeline we just built
from inference import RecommenderPipeline

# Define the expected JSON payload for incoming requests
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5 # Optional parameter to limit results

# Define the structure of the API response
class MethodologyResponse(BaseModel):
    rank: int
    confidence: float
    models: List[str]
    datasets: List[str]
    source_paper: str

app = FastAPI(
    title="Research Methodology Recommender API",
    description="A hybrid RAG-Graph service for recommending AI/ML methodologies.",
    version="1.0.0"
)

# Initialize the pipeline globally so the model stays in memory
print("Booting up Recommendation Engine...")
pipeline = RecommenderPipeline(model_path='models/scibert_reranker')
print("Engine ready. Starting API...")

@app.post("/recommend", response_model=List[MethodologyResponse])
async def get_recommendations(request: QueryRequest):
    try:
        # Pass the natural language query to our Phase 4 pipeline
        raw_results = pipeline.recommend(request.query)
        
        # Format the output to match our Pydantic schema
        formatted_results = []
        for i, res in enumerate(raw_results[:request.top_k]):
            formatted_results.append(
                MethodologyResponse(
                    rank=i + 1,
                    confidence=round(res['relevance_score'] * 100, 2),
                    models=res['models'],
                    datasets=res['datasets'],
                    source_paper=res['paper_title']
                )
            )
            
        return formatted_results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Simple endpoint to verify the microservice is alive."""
    return {"status": "healthy", "service": "Methodology-Rec-API"}

if __name__ == "__main__":
    # Run the server on port 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)