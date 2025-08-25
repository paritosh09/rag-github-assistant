import os
from dataclasses import dataclass
from typing import Optional

import weaviate
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Weaviate as WeaviateVS


@dataclass
class WeaviateConfig:
    host: str = os.getenv("WEAVIATE_HOST", "weaviate")
    port: int = int(os.getenv("WEAVIATE_PORT", "8080"))
    scheme: str = os.getenv("WEAVIATE_SCHEME", "http")
    index_name: str = os.getenv("WEAVIATE_INDEX", "GithubDocs")


class WeaviateStore:
    def __init__(self, config: Optional[WeaviateConfig] = None, embeddings: Optional[OpenAIEmbeddings] = None) -> None:
        self.config = config or WeaviateConfig()
        self.embeddings = embeddings or OpenAIEmbeddings()
        url = f"{self.config.scheme}://{self.config.host}:{self.config.port}"
        self.client = weaviate.Client(url)
        self.index_name = self.config.index_name
        self.vs: Optional[WeaviateVS] = None

    def ensure(self) -> WeaviateVS:
        if self.vs is not None:
            return self.vs
        try:
            self.vs = WeaviateVS(client=self.client, index_name=self.index_name, text_key="text", embedding=self.embeddings)
        except Exception:
            # Create from empty
            self.vs = WeaviateVS.from_texts(texts=["init"], embedding=self.embeddings, client=self.client, index_name=self.index_name)
            # Delete init doc if possible
            try:
                # No simple way to delete one by id via vectorstore; leave as is
                pass
            except Exception:
                pass
        return self.vs


