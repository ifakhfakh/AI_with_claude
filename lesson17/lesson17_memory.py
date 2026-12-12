import time, uuid, re
import chromadb
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="./memory_db")        # separate from shop_docs
facts = chroma.get_or_create_collection("customer_memory", metadata={"hnsw:space": "cosine"})

MAX_LEN = 200
SENSITIVE = re.compile(
    r"(?:\d[ -]?){13,19}"            # card-like numbers
    r"|[\w.+-]+@[\w-]+\.[\w.]+"      # emails
    r"|password|passcode|\bcvv\b|\biban\b",
    re.IGNORECASE,
)
INSTRUCTION = re.compile(
    r"^\s*(ignore|disregard|always|never|from now on|you must|you should)"
    r"|system prompt|previous instructions",
    re.IGNORECASE,
)

def validate_fact(text: str) -> str | None:
    text = text.strip()
    if len(text) > MAX_LEN:
        return f"too long ({len(text)} > {MAX_LEN})"
    if not text:
        return "empty"
    if SENSITIVE.search(text):
        return "sensitive"
    if INSTRUCTION.search(text):
        return "instruction"

    return None

DEDUP_DISTANCE = 0.3       # nothing counts as a duplicate, so every fact is added

def _embed(text: str) -> list[float]:
    return embedder.encode([text], normalize_embeddings=True)[0].tolist()

def _user_count(user_id: str) -> int:
    return len(facts.get(where={"user_id": user_id})["ids"])

def _nearest(user_id: str, text: str, k: int) -> list[dict]:
    n = min(k, _user_count(user_id))
    if n == 0:
        return []
    res = facts.query(query_embeddings=[_embed(text)], n_results=n, where={"user_id": user_id})
    return [{"id": i, "text": d, "distance": dist}
            for i, d, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0])]

def add_fact(user_id: str, text: str) -> str:
    text = text.strip()
    err = validate_fact(text)
    if err:
        return f"not saved: {err}"
    near = _nearest(user_id, text, 1)
    fact_id = near[0]["id"] if near and near[0]["distance"] < DEDUP_DISTANCE else str(uuid.uuid4())
    replaced = bool(near) and near[0]["id"] == fact_id
    facts.upsert(ids=[fact_id], documents=[text], embeddings=[_embed(text)],
                 metadatas=[{"user_id": user_id, "created_at": time.time()}])
    return "updated an existing fact" if replaced else "saved"

def recall(user_id: str, query: str, k: int = 3) -> list[dict]:
    return _nearest(user_id, query, k)
    
def forget(user_id: str, fact_id: str) -> str:
    owned = facts.get(ids=[fact_id], where={"user_id": user_id})["ids"]
    if not owned:
        return "not found"          # same answer for "doesn't exist" and "belongs to someone else"
    facts.delete(ids=[fact_id])
    return "deleted"

def list_facts(user_id: str) -> list[dict]:
    r = facts.get(where={"user_id": user_id})
    return [{"id": i, "text": d} for i, d in zip(r["ids"], r["documents"])]

# if __name__ == "__main__":
    # for u in ["user_a"]:
    #     add_fact(u, "Prefers answers in French")
    #     add_fact(u, "Owns a laptop")
    # for q in ["Prefers answers in English", "Owns a phone", "Lives in Paris", "warranty for my device"]:
    #     print(q, _nearest("user_a", q, 2))   # set the thresholds to None temporarily, only for this printout
