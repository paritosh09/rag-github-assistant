import os
import shutil
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
import json

from dotenv import load_dotenv
from .rag_pipeline import RAGPipeline
from .github_loader import list_repos_for_owner


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    temperature: float = 0.1
    model: Optional[str] = None


class GithubIngestRequest(BaseModel):
    repos: List[str]
    branch: Optional[str] = None
class IngestOwnerRequest(BaseModel):
    owner: str
    owner_type: Optional[str] = "user"  # or "org"
    include_forks: bool = False
    visibility: Optional[str] = "all"  # public|private|all
    branch: Optional[str] = None



def get_env_list(name: str) -> List[str]:
    value = os.getenv(name, "")
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "./backend/storage"))
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

REPOS_DIR = STORAGE_DIR / "repos"
REPOS_DIR.mkdir(parents=True, exist_ok=True)

UPLOADS_DIR = STORAGE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

DB_IMPL = os.getenv("VECTOR_DB", "faiss").lower()
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

load_dotenv()
app = FastAPI(title="GitHub RAG Assistant", version="1.0.0")

# Allow frontend access
frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin, "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


pipeline: Optional[RAGPipeline] = None


@app.on_event("startup")
def on_startup() -> None:
    global pipeline
    pipeline = RAGPipeline(
        storage_dir=str(STORAGE_DIR),
        vector_db=DB_IMPL,
        model_name=DEFAULT_MODEL,
    )
    try:
        pipeline.load_or_initialize()
    except Exception as exc:  # noqa: BLE001
        # Continue with empty index if loading failed
        print(f"[startup] Failed to load index: {exc}")


@app.get("/health")
def health() -> Dict[str, Any]:
    assert pipeline is not None
    return {"status": "ok", "vector_db": pipeline.vector_db, "documents": pipeline.num_documents}


@app.post("/query")
async def query(req: QueryRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty")
    assert pipeline is not None
    try:
        answer, sources = await pipeline.async_answer(
            question=req.question,
            top_k=req.top_k,
            temperature=req.temperature,
            model_override=req.model or DEFAULT_MODEL,
        )
        return {"answer": answer, "sources": sources}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/query_stream")
def query_stream(req: QueryRequest) -> StreamingResponse:
    assert pipeline is not None
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty")
    try:
        generator, sources = pipeline.stream_answer(
            question=req.question,
            top_k=req.top_k,
            temperature=req.temperature,
            model_override=req.model or DEFAULT_MODEL,
        )

        def sse() -> Any:
            yield f"event:sources\ndata:{json.dumps(sources)}\n\n"
            for chunk in generator:
                yield f"data:{chunk}\n\n"
            yield "event:end\ndata:[DONE]\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    assert pipeline is not None
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    saved_paths: List[str] = []
    for uf in files:
        dest_path = UPLOADS_DIR / uf.filename
        # Ensure parent directory exists
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with dest_path.open("wb") as out:
            shutil.copyfileobj(uf.file, out)
        saved_paths.append(str(dest_path))

    try:
        num_chunks = pipeline.ingest_file_paths(saved_paths)
        pipeline.persist()
        return {"files": saved_paths, "chunks": num_chunks}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ingest")
def ingest(req: GithubIngestRequest) -> Dict[str, Any]:
    assert pipeline is not None
    if not req.repos:
        raise HTTPException(status_code=400, detail="No repositories provided")
    try:
        ingested = pipeline.ingest_github_repositories(repo_urls=req.repos, branch=req.branch)
        pipeline.persist()
        return {"ingested_files": ingested}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ingest_owner")
def ingest_owner(req: IngestOwnerRequest) -> Dict[str, Any]:
    assert pipeline is not None
    if not req.owner:
        raise HTTPException(status_code=400, detail="Owner required")
    try:
        clone_urls = list_repos_for_owner(
            owner=req.owner,
            owner_type=(req.owner_type or "user"),
            include_forks=req.include_forks,
            visibility=(req.visibility or "all"),
        )
        ingested = pipeline.ingest_github_repositories(repo_urls=clone_urls, branch=req.branch)
        pipeline.persist()
        return {"owner": req.owner, "repos": clone_urls, "ingested_files": ingested}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)


