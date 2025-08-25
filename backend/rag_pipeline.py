import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Generator

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.base import Embeddings
from openai import OpenAI
from langchain_community.vectorstores import FAISS, Weaviate as WeaviateVS

from .github_loader import clone_or_update_repo, load_documents_from_paths


DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150


@dataclass
class SourceRef:
    source: str
    score: Optional[float]
    snippet: str


class SimpleOpenAIEmbeddings(Embeddings):
    def __init__(self, model: str | None = None) -> None:
        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors: List[List[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend([d.embedding for d in resp.data])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        resp = self.client.embeddings.create(model=self.model, input=[text])
        return resp.data[0].embedding


class RAGPipeline:
    def __init__(
        self,
        storage_dir: str,
        vector_db: str = "faiss",
        model_name: str = "gpt-4o-mini",
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.vector_db = vector_db
        self.model_name = model_name
        self._embeddings: Optional[Embeddings] = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", DEFAULT_CHUNK_SIZE)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)),
            separators=["\n\n", "\n", ". ", " "]
        )
        self._vs: Optional[Any] = None
        self._docs_count: int = 0
        (self.storage_dir / "faiss").mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "repos").mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "uploads").mkdir(parents=True, exist_ok=True)

    # Public API
    def load_or_initialize(self) -> None:
        if self.vector_db == "faiss":
            # Defer loading the FAISS index until first retrieval/ingest
            self._vs = None
            self._docs_count = 0
        elif self.vector_db == "weaviate":
            # Lazy init in _ingest_documents or retrieve
            self._vs = None
            self._docs_count = 0
        else:
            raise NotImplementedError("Unsupported VECTOR_DB. Supported: faiss, weaviate")

    def persist(self) -> None:
        if self._vs is None:
            return
        if isinstance(self._vs, FAISS):
            index_dir = self.storage_dir / "faiss"
            self._vs.save_local(str(index_dir))
        else:
            # Weaviate persists itself
            pass

    @property
    def num_documents(self) -> int:
        return self._docs_count

    def ingest_file_paths(self, paths: List[str]) -> int:
        documents = load_documents_from_paths(paths)
        return self._ingest_documents(documents)

    def ingest_github_repositories(self, repo_urls: List[str], branch: Optional[str] = None) -> List[str]:
        repo_base = self.storage_dir / "repos"
        collected_paths: List[str] = []
        for url in repo_urls:
            repo_path = clone_or_update_repo(url, repo_base, branch)
            for ext in (
                ".md", ".markdown", ".rst", ".txt",
                ".py", ".js", ".ts", ".tsx", ".jsx",
                ".go", ".java", ".rb", ".rs", ".c", ".cpp", ".cs",
                ".sh", ".yml", ".yaml", ".toml", ".json"
            ):
                for p in repo_path.rglob(f"*{ext}"):
                    if any(part in {".git", "node_modules", "dist", "build", "out", ".next"} for part in p.parts):
                        continue
                    collected_paths.append(str(p))
        self.ingest_file_paths(collected_paths)
        return collected_paths

    def retrieve(self, question: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        if self._vs is None:
            if self.vector_db == "weaviate":
                # Initialize interface to remote store
                self._ensure_weaviate()
            else:
                # Try lazy load FAISS index from disk
                index_dir = self.storage_dir / "faiss"
                try:
                    self._vs = FAISS.load_local(
                        str(index_dir),
                        self._get_embeddings(),
                        allow_dangerous_deserialization=True,
                    )
                    self._docs_count = len(self._vs.docstore._dict)  # type: ignore[attr-defined]
                except Exception:
                    return []
        assert self._vs is not None
        docs_and_scores = self._vs.similarity_search_with_score(question, k=top_k)
        return docs_and_scores

    def answer(self, question: str, top_k: int = 5, temperature: float = 0.1, model_override: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
        docs_with_scores = self.retrieve(question, top_k=top_k)
        context_blocks: List[str] = []
        sources_payload: List[Dict[str, Any]] = []
        for doc, score in docs_with_scores:
            snippet = doc.page_content[:800]
            context_blocks.append(f"Source: {doc.metadata.get('source', 'unknown')}\n{snippet}")
            sources_payload.append({
                "source": doc.metadata.get("source", "unknown"),
                "score": float(score) if score is not None else None,
                "snippet": snippet,
            })

        system_prompt = (
            "You are a helpful assistant that answers questions using the provided GitHub context. "
            "Cite file paths that support the answer. If unsure, say you are unsure."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{os.linesep.join(context_blocks)}\n\n"
            "Answer concisely and include referenced file paths when applicable."
        )

        client = OpenAI()
        completion = client.chat.completions.create(
            model=model_override or self.model_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = completion.choices[0].message.content if completion.choices else ""
        return answer_text, sources_payload

    def stream_answer(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.1,
        model_override: Optional[str] = None,
    ) -> Tuple[Generator[str, None, None], List[Dict[str, Any]]]:
        docs_with_scores = self.retrieve(question, top_k=top_k)
        context_blocks: List[str] = []
        sources_payload: List[Dict[str, Any]] = []
        for doc, score in docs_with_scores:
            snippet = doc.page_content[:800]
            context_blocks.append(f"Source: {doc.metadata.get('source', 'unknown')}\n{snippet}")
            sources_payload.append({
                "source": doc.metadata.get("source", "unknown"),
                "score": float(score) if score is not None else None,
                "snippet": snippet,
            })

        system_prompt = (
            "You are a helpful assistant that answers questions using the provided GitHub context. "
            "Cite file paths that support the answer. If unsure, say you are unsure."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{os.linesep.join(context_blocks)}\n\n"
            "Answer concisely and include referenced file paths when applicable."
        )

        client = OpenAI()
        stream = client.chat.completions.create(
            model=model_override or self.model_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
        )

        def generator() -> Generator[str, None, None]:
            for event in stream:
                delta = event.choices[0].delta if event.choices else None
                if delta and getattr(delta, "content", None):
                    yield delta.content  # type: ignore[attr-defined]

        return generator(), sources_payload

    async def async_answer(self, question: str, top_k: int = 5, temperature: float = 0.1, model_override: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.answer, question, top_k, temperature, model_override)

    # Internal
    def _ingest_documents(self, documents: List[Document]) -> int:
        if not documents:
            return 0
        chunks = self.text_splitter.split_documents(documents)
        if self.vector_db == "faiss":
            if self._vs is None:
                self._vs = FAISS.from_documents(chunks, self._get_embeddings())
            else:
                self._vs.add_documents(chunks)
        elif self.vector_db == "weaviate":
            self._ensure_weaviate()
            assert isinstance(self._vs, WeaviateVS)
            self._vs.add_documents(chunks)
        else:
            raise NotImplementedError
        self._docs_count += len(chunks)
        return len(chunks)

    def _ensure_weaviate(self) -> None:
        if self._vs is not None:
            return
        import weaviate

        host = os.getenv("WEAVIATE_HOST", "weaviate")
        port = int(os.getenv("WEAVIATE_PORT", "8080"))
        scheme = os.getenv("WEAVIATE_SCHEME", "http")
        index_name = os.getenv("WEAVIATE_INDEX", "GithubDocs")
        url = f"{scheme}://{host}:{port}"
        client = weaviate.Client(url)
        self._vs = WeaviateVS(client=client, index_name=index_name, text_key="text", embedding=self._get_embeddings())

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = SimpleOpenAIEmbeddings()
        return self._embeddings


