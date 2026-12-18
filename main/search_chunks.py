"""Index the full corpus (data/corpus: PDF, DOCX, Markdown, HTML, XLSX, EML; see
ingest.py) once in an in-memory Chroma store, then compare raw vs
LangChain-rewritten queries against that same index.

Embeddings come from OpenRouter (openai/text-embedding-3-small). The query
rewrite uses the chat model named in OPENROUTER_CHAT_MODEL, called through
OpenRouter. Settings are read from the environment or .env; the API key is
never printed.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from main.ingest import load_corpus, problem_records

EMBEDDING_MODEL = "openai/text-embedding-3-small"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDINGS_URL = f"{OPENROUTER_BASE_URL}/embeddings"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
QUERIES = [
    "Wer fordert bei einem internen Wechsel die nötigen Zugriffsrechte an?",
    "Ich wechsle intern das Team.\nWer stellt den Antrag für meine neuen Zugänge?",
]
TARGET_SECTION = "EMP-003.1"
TOP_K = 3
EMBED_BATCH = 64

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You rewrite user questions into a single search query for an IT support "
        "knowledge base. Rules:\n"
        "- Return exactly one search query on one line, nothing else.\n"
        "- Keep the language of the question.\n"
        "- Keep the intent unchanged.\n"
        "- Do not answer the question.\n"
        "- Do not add facts, names, systems or details that are not in the question.\n"
        "- No quotes, labels, explanations or lists.",
    ),
    ("human", "{question}"),
])


def read_setting(name, required=True):
    value = os.environ.get(name, "").strip()
    if not value and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, raw = line.partition("=")
            if sep and key.strip() == name:
                value = raw.strip().strip('"').strip("'")
    if required and not value:
        sys.exit(f"{name} is not set (environment or .env)")
    return value


REWRITE_TAG = "query_rewrite"  # run tag on the query-rewrite chain, so usage logs can name the step

# name -> function(purpose, requested_model, payload, error); called once per embeddings request.
# purpose is "query" (one search) or "index" (building an index). Observers must not raise.
EMBEDDING_OBSERVERS = {}


def _notify_embedding(purpose, payload, error=None):
    for observer in list(EMBEDDING_OBSERVERS.values()):
        try:
            observer(purpose, EMBEDDING_MODEL, payload, error)
        except Exception:  # noqa: BLE001 - usage observation must never break a search
            pass


def embed(texts, api_key, purpose="query"):
    body = json.dumps({"model": EMBEDDING_MODEL, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        EMBEDDINGS_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as err:
        _notify_embedding(purpose, None, f"HTTPError {err.code}")
        sys.exit(f"OpenRouter embeddings request failed: HTTP {err.code} {err.read().decode('utf-8', 'replace')}")
    _notify_embedding(purpose, payload)
    data = sorted(payload["data"], key=lambda item: item["index"])
    if len(data) != len(texts):
        sys.exit(f"expected {len(texts)} embeddings, got {len(data)}")
    return [item["embedding"] for item in data]


def load_chunks():
    """All corpus chunks. Files that were not indexed are reported on stderr, never skipped silently."""
    chunks, records = load_corpus()
    problems = problem_records(records)
    if problems:
        print(f"Corpus: {len(problems)} of {len(records)} files not indexed:", file=sys.stderr)
        for record in problems:
            print(f"  - {record['path']} ({record['status']}): {record['reason']}", file=sys.stderr)
    return chunks


COLLECTION_NAME = "corpus_chunks"
INDEX_DIR = Path(__file__).resolve().parents[1] / "index"
ACTIVE_FILE = INDEX_DIR / "ACTIVE"


def build_index(chunks, api_key, path=None, metadata=None):
    """Embed the chunks into a new Chroma collection: in memory, or on disk at path."""
    settings = Settings(anonymized_telemetry=False)
    if path is None:
        client = chromadb.EphemeralClient(settings=settings)
    else:
        if Path(path).exists():
            sys.exit(f"index folder already exists: {path}")
        client = chromadb.PersistentClient(path=str(path), settings=settings)
    collection = client.create_collection(
        COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata=metadata or {"ingestion": "legacy (ingest.py, in memory)"},
    )
    texts = [c["text"] for c in chunks]
    embeddings = []
    for start in range(0, len(texts), EMBED_BATCH):
        embeddings.extend(embed(texts[start:start + EMBED_BATCH], api_key, purpose="index"))
    collection.add(
        ids=[f"{c['metadata']['path']}#{i}" for i, c in enumerate(chunks)],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    return collection


def active_index_path():
    """The promoted on-disk index named in index/ACTIVE, or None."""
    if not ACTIVE_FILE.exists():
        return None
    path = INDEX_DIR / ACTIVE_FILE.read_text(encoding="utf-8").strip()
    return path if path.is_dir() else None


def open_persistent_index(path):
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_collection(COLLECTION_NAME)


def promote_index(path):
    """Make an on-disk index the active one. The previous index folder is kept."""
    tmp = ACTIVE_FILE.with_suffix(".tmp")
    tmp.write_text(Path(path).name, encoding="utf-8")
    os.replace(tmp, ACTIVE_FILE)


def open_index(api_key):
    """The active on-disk index if one was promoted, else the in-memory index from ingest.py."""
    path = active_index_path()
    if path is not None:
        return open_persistent_index(path)
    return build_index(load_chunks(), api_key)


def build_rewriter(api_key, chat_model):
    llm = ChatOpenAI(model=chat_model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    return REWRITE_PROMPT | llm | StrOutputParser()


def rewrite(rewriter, question):
    text = rewriter.invoke({"question": question})
    lines = [line.strip().strip('"').strip("'").strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        sys.exit("query rewrite returned an empty result")
    return lines[0]


def search(collection, query, api_key):
    result = collection.query(
        query_embeddings=embed([query], api_key),
        n_results=TOP_K,
        include=["metadatas", "distances"],
    )
    return list(zip(result["metadatas"][0], result["distances"][0]))


def print_hits(label, query, hits):
    print(f"  {label} query: {' '.join(query.split())}")
    target_rank = None
    for rank, (meta, dist) in enumerate(hits, start=1):
        print(f"    #{rank}  {meta['heading']}  (distance {dist:.4f})")
        if target_rank is None and meta["heading"].split()[0] == TARGET_SECTION:
            target_rank = rank
    status = f"rank #{target_rank}" if target_rank else f"not in top {TOP_K}"
    print(f"    {TARGET_SECTION}: {status}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")

    chunks = load_chunks()
    collection = build_index(chunks, api_key)
    print(f"Chunks indexed in Chroma: {collection.count()} (embeddings: {EMBEDDING_MODEL})")
    print(f"Rewrite model: {chat_model}")

    rewriter = build_rewriter(api_key, chat_model)
    for number, question in enumerate(QUERIES, start=1):
        rewritten = rewrite(rewriter, question)
        print(f"\nQuestion {number}")
        print_hits("Raw", question, search(collection, question, api_key))
        print()
        print_hits("Rewritten", rewritten, search(collection, rewritten, api_key))


if __name__ == "__main__":
    main()
