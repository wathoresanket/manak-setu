import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (safe no-op if file doesn't exist)
load_dotenv(Path(__file__).parent / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

# Ensure we can import from src
sys.path.insert(0, str(Path(__file__).parent / "src"))

from retriever import BISRetriever
import llm_engine

app = FastAPI(title="ManakSetu API — BIS Standards Navigator")

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold singletons
retriever = None
llm_module = None

@app.on_event("startup")
async def startup_event():
    global retriever, llm_module
    print("ManakSetu: Loading BIS retriever indexes...")
    retriever = BISRetriever(index_dir="indexes", data_dir="data", use_reranker=False)
    print("ManakSetu: API ready.")

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResponse(BaseModel):
    query: str
    intent: str
    confidence: float
    primary: List[Dict[str, Any]]
    related: List[Dict[str, Any]]

class RationaleRequest(BaseModel):
    query: str
    primary_results: List[Dict[str, Any]]

class RationaleResponse(BaseModel):
    rationale: str
    checklist: List[str]

@app.post("/api/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever not loaded yet")
    try:
        results = retriever.retrieve(request.query, top_k=request.top_k)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/rationale", response_model=RationaleResponse)
async def rationale(request: RationaleRequest):
    if not os.environ.get("GROQ_API_KEY"):
        return {
            "rationale": "No Groq API key configured. Set GROQ_API_KEY in the backend environment to enable AI rationale.",
            "checklist": ["Set GROQ_API_KEY environment variable on the backend."]
        }
    try:
        result = llm_engine.generate_rationale(request.query, request.primary_results)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files (the built Vite app) to the root
frontend_dir = Path(__file__).parent / "frontend" / "dist"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
else:
    print(f"Warning: Frontend build directory not found at {frontend_dir}. Running API only.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
