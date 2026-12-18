"""FastAPI application entrypoint for NexusAI."""

from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.agents.llm_client import LLMClient
from app.agents.orchestrator import MultiAgentOrchestrator
from app.config import get_settings
from app.data.analyst import DataAnalystEngine
from app.eval.evaluator import run_evaluation
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.ingestion import chunk_text, extract_text_from_bytes, generate_doc_id
from app.schemas import DocumentInfo, EvalSummaryResponse, QueryRequest, QueryResponse

settings = get_settings()
retriever = HybridRetriever()
analyst = DataAnalystEngine()
llm_client = LLMClient(settings)
orchestrator = MultiAgentOrchestrator(
    settings=settings,
    retriever=retriever,
    analyst=analyst,
    llm=llm_client,
)


def _load_sample_data() -> None:
    """Auto-load sample_data files on startup if available."""
    candidate_dirs = [
        Path(__file__).resolve().parents[2] / "sample_data",
        Path("/app/sample_data"),
    ]
    sample_dir = next((d for d in candidate_dirs if d.exists()), None)
    if not sample_dir:
        return

    for path in sorted(sample_dir.iterdir()):
        if not path.is_file():
            continue
        raw = path.read_bytes()
        doc_id = generate_doc_id(path.name)
        if path.suffix.lower() == ".csv":
            analyst.load_csv(doc_id, path.name, raw)
        elif path.suffix.lower() in (".md", ".txt", ".pdf"):
            text = extract_text_from_bytes(path.name, raw)
            chunks = chunk_text(
                text,
                doc_id=doc_id,
                source=path.name,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            retriever.add_chunks(doc_id, path.name, chunks)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_sample_data()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Multi-Agent Hybrid RAG & Pandas Data Intelligence Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_provider": llm_client.resolve_provider(),
        "indexed_chunks": retriever.chunk_count,
        "loaded_datasets": len(analyst.datasets),
    }


@app.get("/api/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    docs = [DocumentInfo(**d) for d in retriever.documents]
    datasets = [DocumentInfo(**d) for d in analyst.datasets]
    return docs + datasets


@app.post("/api/upload", response_model=DocumentInfo)
async def upload_file(file: UploadFile = File(...)) -> DocumentInfo:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    lower = file.filename.lower()
    doc_id = generate_doc_id(file.filename)

    if lower.endswith(".csv"):
        meta = analyst.load_csv(doc_id, file.filename, content)
        return DocumentInfo(**meta)

    if lower.endswith((".pdf", ".md", ".txt")):
        text = extract_text_from_bytes(file.filename, content)
        chunks = chunk_text(
            text,
            doc_id=doc_id,
            source=file.filename,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found.")
        retriever.add_chunks(doc_id, file.filename, chunks)
        return DocumentInfo(
            doc_id=doc_id,
            filename=file.filename,
            doc_type="document",
            chunk_count=len(chunks),
        )

    raise HTTPException(
        status_code=400,
        detail="Unsupported file type. Upload .pdf, .md, .txt, or .csv.",
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_agents(req: QueryRequest) -> QueryResponse:
    return await orchestrator.run(
        query=req.query,
        session_id=req.session_id,
        top_k=req.top_k,
        provider=req.provider,
    )


@app.post("/api/query/stream")
async def query_agents_stream(req: QueryRequest) -> StreamingResponse:
    async def event_generator():
        async for event in orchestrator.run_stream(
            query=req.query,
            session_id=req.session_id,
            top_k=req.top_k,
            provider=req.provider,
        ):
            yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/eval/run", response_model=EvalSummaryResponse)
async def run_eval_benchmark() -> EvalSummaryResponse:
    return await run_evaluation(orchestrator)
