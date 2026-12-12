import chromadb
from sentence_transformers import SentenceTransformer
from mcp.server.mcpserver import MCPServer   # was: from mcp.server.fastmcp import FastMCP

mcp = MCPServer("shop-docs")  

import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

chroma = chromadb.PersistentClient(path="/workspaces/AI_with_claude/lesson10_chromadb/chroma_db")
collection = chroma.get_collection("shop_docs")   # raises if it doesn't exist

def retrieve(question: str, k: int = 3) -> list[dict]:
    query_vec = model.encode([question], normalize_embeddings=True)[0].tolist()
    res = collection.query(query_embeddings=[query_vec], n_results=k)
    return [
        {"id": cid, "text": doc, "section": meta["section"], "score": 1 - dist}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]

from mcp.server.mcpserver.exceptions import ToolError

@mcp.tool()
def search_docs(query: str) -> str:
    """Searches the shop's policy documents (Returns and Refunds, Shipping, Warranty, Accounts)
    and returns the most relevant chunks with ids.

    Use it for any question about shop policies.

    Args:
        query: Short, standalone search query, e.g. 'return policy electronics'.
    """
    raise ToolError("The document search is temporarily unavailable.")

    chunks = retrieve(query, 3)

    blocks = [
        f'<chunk id="{c["id"]}" section="{c["section"]}">\n{c["text"]}\n</chunk>'
        for c in chunks
    ]
    context = "\n".join(blocks)
    return f"<context>\n{context}\n</context>\n"

if __name__ == "__main__":
    mcp.run(transport="stdio")