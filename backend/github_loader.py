import os
from pathlib import Path
from typing import Iterable, List, Optional
import requests

from git import Repo, GitCommandError
from langchain.schema import Document


DEFAULT_INCLUDE_EXTS = {
    ".md", ".markdown", ".rst", ".txt",
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".go", ".java", ".rb", ".rs", ".c", ".cpp", ".cs",
    ".sh", ".yml", ".yaml", ".toml", ".json"
}

EXCLUDE_DIRS = {".git", "node_modules", "dist", "build", "out", ".next", ".venv", "venv"}


def clone_or_update_repo(url: str, base_dir: Path, branch: str | None = None) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    name = url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    repo_dir = base_dir / name
    if repo_dir.exists():
        try:
            repo = Repo(str(repo_dir))
            repo.git.fetch()
            if branch:
                repo.git.checkout(branch)
                repo.git.pull("origin", branch)
            else:
                repo.git.pull()
        except GitCommandError as exc:  # noqa: PERF203
            print(f"[git] Failed to update {url}: {exc}")
    else:
        env = os.environ.copy()
        token = os.getenv("GITHUB_TOKEN")
        clone_url = url
        if token and url.startswith("https://") and "@" not in url:
            # Inject token for higher rate limits
            clone_url = url.replace("https://", f"https://{token}:x-oauth-basic@")
        repo = Repo.clone_from(clone_url, str(repo_dir))
        if branch:
            try:
                repo.git.checkout(branch)
            except GitCommandError as exc:
                print(f"[git] Failed to checkout {branch} on {url}: {exc}")
    return repo_dir


def _iter_files(paths: Iterable[str | Path], include_exts: set[str] | None = None) -> List[Path]:
    include_exts = include_exts or DEFAULT_INCLUDE_EXTS
    results: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for sub in p.rglob("*"):
                if not sub.is_file():
                    continue
                if any(part in EXCLUDE_DIRS for part in sub.parts):
                    continue
                if sub.suffix.lower() in include_exts:
                    results.append(sub)
        elif p.is_file():
            if p.suffix.lower() in include_exts:
                results.append(p)
    return results


def load_documents_from_paths(paths: Iterable[str | Path]) -> List[Document]:
    files = _iter_files(paths)
    documents: List[Document] = []
    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            print(f"[loader] Failed to read {file_path}: {exc}")
            continue
        documents.append(Document(page_content=text, metadata={"source": str(file_path)}))
    return documents


def _github_request(url: str, params: Optional[dict] = None) -> requests.Response:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(url, headers=headers, params=params or {}, timeout=30)
    resp.raise_for_status()
    return resp


def list_repos_for_owner(owner: str, owner_type: str = "user", include_forks: bool = False, visibility: str = "all") -> List[str]:
    """
    List repositories for a GitHub user or org and return clone URLs.

    owner_type: "user" or "org"
    visibility: "all" | "public" | "private" (private requires token)
    """
    if owner_type not in {"user", "org"}:
        raise ValueError("owner_type must be 'user' or 'org'")
    base = f"https://api.github.com/{'users' if owner_type=='user' else 'orgs'}/{owner}/repos"
    page = 1
    per_page = 100
    results: List[str] = []
    while True:
        params = {"per_page": per_page, "page": page, "type": "all", "sort": "pushed", "visibility": visibility}
        resp = _github_request(base, params)
        items = resp.json()
        if not isinstance(items, list) or not items:
            break
        for repo in items:
            if not include_forks and repo.get("fork"):
                continue
            clone_url = repo.get("clone_url")
            if clone_url:
                results.append(clone_url)
        if len(items) < per_page:
            break
        page += 1
    return results


