"""Index all evidence sources into ChromaDB."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.config import Settings

DATA_DIR = Path(os.getenv("DATA_DIR", "data/synthetic_data"))
SLACK_PATH = Path(os.getenv("SLACK_DATA_PATH", "synthetic_slack/slack_updates.json"))
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

COLLECTION_NAME = "deal_evidence"


def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))


def _get_or_create_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _index_gong_summaries(collection: chromadb.Collection) -> int:
    path = DATA_DIR / "gong" / "gong_call_summaries.tsv"
    df = pd.read_csv(path, sep="\t")
    docs, ids, metas = [], [], []
    for _, row in df.iterrows():
        text = (
            f"Call: {row['title']}\n"
            f"Date: {row['call_date']}\nStage: {row['stage_at_call']}\n"
            f"Participants: {row['participants']}\n"
            f"Summary: {row['summary']}\n"
            f"Key Points: {row['key_points']}\n"
            f"Sentiment: {row['customer_sentiment']}\n"
            f"Risks: {row['risks']}\n"
            f"Next Steps: {row['next_steps']}"
        )
        doc_id = f"gong_summary_{row['call_id']}"
        docs.append(text)
        ids.append(doc_id)
        metas.append({
            "opportunity_id": str(row["opportunity_id"]),
            "account_id": str(row["account_id"]),
            "source_type": "gong",
            "source_id": f"call_id={row['call_id']}",
            "source_file": "synthetic_data/gong/gong_call_summaries.tsv",
            "source_access_level": str(row.get("source_access_level", "standard")),
            "call_date": str(row["call_date"]),
        })
    collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return len(docs)


def _index_gong_transcripts(collection: chromadb.Collection) -> int:
    transcript_dir = DATA_DIR / "gong" / "transcripts"
    count = 0
    for md_file in transcript_dir.glob("*.md"):
        text = md_file.read_text(encoding="utf-8")
        # Extract metadata from header
        opp_match = re.search(r"\*\*Opportunity:\*\*\s*(\S+)", text)
        acc_match = re.search(r"\*\*Account:\*\*\s*(\S+)", text)
        date_match = re.search(r"\*\*Date:\*\*\s*(\S+)", text)
        level_match = re.search(r"\*\*Source access level:\*\*\s*(\S+)", text)
        # Extract call_id from filename e.g. OPP-1001_CALL-001.md
        call_id_match = re.search(r"(CALL-\d+)", md_file.stem)

        opp_id = opp_match.group(1) if opp_match else "unknown"
        acc_id = acc_match.group(1) if acc_match else "unknown"
        call_date = date_match.group(1) if date_match else "unknown"
        access_level = level_match.group(1) if level_match else "standard"
        call_id = call_id_match.group(1) if call_id_match else md_file.stem

        # Chunk by speaker turns (split on blank line groups)
        chunks = [c.strip() for c in re.split(r"\n{2,}", text) if c.strip() and len(c.strip()) > 50]

        for i, chunk in enumerate(chunks):
            doc_id = f"transcript_{call_id}_chunk{i}"
            collection.upsert(
                documents=[chunk],
                ids=[doc_id],
                metadatas=[{
                    "opportunity_id": opp_id,
                    "account_id": acc_id,
                    "source_type": "gong",
                    "source_id": f"call_id={call_id}",
                    "source_file": f"synthetic_data/gong/transcripts/{md_file.name}",
                    "source_access_level": access_level,
                    "call_date": call_date,
                    "chunk_index": i,
                }],
            )
            count += 1
    return count


def _index_pricing_notes(collection: chromadb.Collection) -> int:
    path = DATA_DIR / "pricing" / "pricing_notes.tsv"
    df = pd.read_csv(path, sep="\t")
    docs, ids, metas = [], [], []
    for _, row in df.iterrows():
        text = (
            f"Pricing Note {row['pricing_note_id']} for {row['opportunity_id']}:\n"
            f"Current ACV: {row['current_acv']} | Proposed ACV: {row['proposed_acv']}\n"
            f"Requested Discount: {row['requested_discount']}% | Renewal Uplift: {row['renewal_uplift']}%\n"
            f"Commercial Risk: {row['commercial_risk']} | Approval Status: {row['approval_status']}\n"
            f"Notes: {row['pricing_notes']}"
        )
        doc_id = f"pricing_{row['pricing_note_id']}"
        docs.append(text)
        ids.append(doc_id)
        metas.append({
            "opportunity_id": str(row["opportunity_id"]),
            "source_type": "pricing",
            "source_id": f"pricing_note_id={row['pricing_note_id']}",
            "source_file": "synthetic_data/pricing/pricing_notes.tsv",
            "source_access_level": "sensitive_pricing",
            "approval_status": str(row.get("approval_status", "")),
            "commercial_risk": str(row.get("commercial_risk", "")),
        })
    collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return len(docs)


def _index_deal_desk_policy(collection: chromadb.Collection) -> int:
    path = DATA_DIR / "policies" / "deal_desk_policy.md"
    text = path.read_text(encoding="utf-8")
    chunks = [c.strip() for c in re.split(r"\n{2,}", text) if c.strip() and len(c.strip()) > 20]
    for i, chunk in enumerate(chunks):
        collection.upsert(
            documents=[chunk],
            ids=[f"policy_chunk_{i}"],
            metadatas=[{
                "opportunity_id": "ALL",
                "source_type": "policies",
                "source_id": f"policy_chunk={i}",
                "source_file": "synthetic_data/policies/deal_desk_policy.md",
                "source_access_level": "standard",
                "chunk_index": i,
            }],
        )
    return len(chunks)


def _index_slack(collection: chromadb.Collection) -> int:
    with open(SLACK_PATH, encoding="utf-8") as f:
        messages = json.load(f)
    docs, ids, metas = [], [], []
    for msg in messages:
        text = (
            f"[Slack #{msg['channel']}] {msg['author_role']} ({msg['timestamp']}):\n{msg['text']}"
        )
        docs.append(text)
        ids.append(f"slack_{msg['message_id']}")
        metas.append({
            "opportunity_id": msg["opportunity_id"],
            "source_type": "slack",
            "source_id": f"message_id={msg['message_id']}",
            "source_file": "synthetic_slack/slack_updates.json",
            "source_access_level": msg.get("source_access_level", "internal"),
            "timestamp": msg["timestamp"],
            "author_role": msg["author_role"],
        })
    collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return len(docs)


def build_index(reset: bool = False) -> dict[str, int]:
    client = _get_client()
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = _get_or_create_collection(client)

    counts: dict[str, int] = {}
    counts["gong_summaries"] = _index_gong_summaries(collection)
    counts["gong_transcripts"] = _index_gong_transcripts(collection)
    counts["pricing_notes"] = _index_pricing_notes(collection)
    counts["deal_desk_policy"] = _index_deal_desk_policy(collection)
    counts["slack_updates"] = _index_slack(collection)
    counts["total"] = sum(counts.values())
    return counts


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    result = build_index(reset=True)
    print("Indexing complete:")
    for k, v in result.items():
        print(f"  {k}: {v}")
