from pathlib import Path
from typing import Optional

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


class FaissStore:
    def __init__(self, storage_dir: str, embeddings: Optional[OpenAIEmbeddings] = None) -> None:
        self.storage_dir = Path(storage_dir)
        self.embeddings = embeddings or OpenAIEmbeddings()
        self.index_dir = self.storage_dir / "faiss"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vs: Optional[FAISS] = None

    def load(self) -> Optional[FAISS]:
        try:
            self.vs = FAISS.load_local(str(self.index_dir), self.embeddings, allow_dangerous_deserialization=True)
            return self.vs
        except Exception:
            return None

    def save(self, vs: FAISS) -> None:
        vs.save_local(str(self.index_dir))


