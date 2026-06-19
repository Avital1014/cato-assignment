# Cato Strategic Deal Intelligence Assistant

A multi-agent AI system that generates **Strategic Deal Intelligence Briefs** for enterprise sales negotiations. Given a sales opportunity ID and a user identity, it retrieves grounded evidence from Gong calls, Salesforce CRM, pricing notes, internal policies, and Slack updates — then synthesizes a structured brief with recommended next actions, a stakeholder map, and an approval flow for sensitive items.

---

## If you just want to see the results

All four demo scenarios have been pre-run against a live Claude API. The outputs are committed to this repo under `sample_outputs/`:

| File | What it shows |
|---|---|
| `sample_outputs/brief_OPP-1001_USR-5001.md` | Full brief — standard authorized renewal (Northstar Foods) |
| `sample_outputs/brief_OPP-1001_USR-5001.pdf` | The same brief exported as PDF (the UI offers Markdown or PDF download) |
| `sample_outputs/brief_OPP-1003_authorized.md` | Full brief — restricted account with approval flow (Eclipse Dynamics) |
| `sample_outputs/denial_OPP-1003_unauthorized.json` | Access denied response — zero data leakage |
| `sample_outputs/approval_flow_OPP-1003.json` | Approval items surfaced for pricing and legal review |
| `sample_outputs/trace_example.json` | Full agent trace — prompts, responses, token counts, costs |
| `sample_outputs/slack_updates.json` | The synthetic Slack data generated for this project |

To run the eval pipeline against those saved artifacts (no API key needed):

```bash
python -m eval.runner --from-saved
```

This replays all assertions against the pre-run outputs and prints a pass/fail report.

---

## Running it yourself (requires an Anthropic API key)

### 1. Clone and install

```bash
git clone <this-repo>
cd cato-deal-intelligence
pip install -r requirements.txt
```

### 2. Get an API key

Sign up at [console.anthropic.com](https://console.anthropic.com) and create an API key. The free tier is sufficient to run all four demo scenarios — total cost is approximately $0.08 per full run.

### 3. Configure environment

```bash
cp .env.example .env
# Open .env and set ANTHROPIC_API_KEY=your_key_here
```

### 4. Download the synthetic data

```bash
git clone https://github.com/danaabramov/Cato-IS-AI-Engineer-Exam.git data
```

### 5. Build the vector index

This indexes all Gong transcripts, call summaries, pricing notes, policies, and Slack updates into a local ChromaDB collection. It runs in about 30 seconds and only needs to be done once.

```bash
python -m src.rag.indexer
```

### 6. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Use the sidebar to select a scenario and click **Generate Brief**.

---

## The four demo scenarios

| Scenario | Opportunity | User | What to expect |
|---|---|---|---|
| Standard renewal | OPP-1001 | USR-5001 (Maya Levin) | Full 9-section brief, no approval gates, Slack message SLACK-001 cited |
| Technical expansion | OPP-1002 | USR-5002 (Owen Patel) | Full brief, proof-of-concept closeout, competitor CloudShield identified |
| Restricted + approval flow | OPP-1003 | USR-5003 (Nora Chen) | Brief generated, pricing and legal items surface as approval cards |
| Unauthorized access | OPP-1003 | USR-5007 (Harper Noor) | Access denied screen, no evidence chunks returned, no brief |

---

## Architecture

### Agent pipeline

```
Streamlit UI (app.py)
    │
    └─► Pipeline (src/graph.py)
            │
            ├─► 1. PermissionChecker     (src/permissions.py)
            │       3-layer check: account access → restricted flag → source type
            │
            ├─► 2. DealContextAgent      (src/agents/deal_context_agent.py)
            │       Loads Salesforce records deterministically — no LLM
            │
            ├─► 3. Retrieval             (src/rag/retriever.py)
            │       ChromaDB semantic search → permission filter → reranker
            │       + dedicated Slack query to ensure informal updates surface
            │       + prompt injection scan on all retrieved text
            │
            ├─► 4. ConversationAgent + StakeholderAgent  (run in parallel — Claude Haiku)
            │       ConversationAgent (src/agents/conversation_agent.py):
            │           extracts buyer signals, objections, competitors, action items
            │       StakeholderAgent  (src/agents/stakeholder_agent.py):
            │           classifies each contact as economic buyer / champion / blocker / procurement
            │       Both depend only on the retrieved evidence, so they run concurrently
            │       on a thread pool to cut wall-clock time.
            │
            ├─► 5. NegotiationAgent      (src/agents/negotiation_agent.py)    Claude Sonnet
            │       Synthesizes recommended next actions with citations
            │
            ├─► 6. Guardrails            (src/guardrails.py)
            │       Post-generation scan: customer-facing language, hallucinated citations,
            │       unsupported discount claims — flags violations for approval
            │
            ├─► 7. Approval gate         (src/approval.py)
            │       Sensitive items surface as cards in the Streamlit UI
            │       Pipeline waits until all items are approved or rejected
            │
            └─► 8. BriefCompiler         (src/brief_formatter.py)
                    Renders the 9-section brief — downloadable as Markdown or PDF
```

### Graph flow

```
START → permission_check
  ├─ DENIED → denied (END)
  └─ ALLOWED →
        deal_context → retrieval → ┌─ conversation ─┐ (parallel)
                                   └─ stakeholder ──┘
                                          │
                                  negotiation → guardrails → cost_summary
                                                                    │
                                                              approval_check
                                                                ├─ needs_approval → approval_wait
                                                                │                   (Streamlit shows cards)
                                                                └─ approved → brief_compile → END
```

### Architecture diagrams

- `signin_discovery_highlevel.drawio` — logical view: agents, RAG, state, approval, guardrails, observability
- `signin_discovery_sequence.drawio` — sequence view: request flow, LLM calls, human approval loop

---

## Permission model

Every retrieval is filtered through three layers:

1. **Account access** — user's `allowed_account_ids` must include the opportunity's account
2. **Source type whitelist** — user's `allowed_source_types` (e.g. some users cannot retrieve pricing or Slack)
3. **Restricted account flag** — `can_view_restricted_account: true` required for OPP-1003 (Eclipse Dynamics)
4. **Sensitive pricing gate** — `can_view_sensitive_pricing: true` required for pricing notes flagged as sensitive

Permission data lives in `data/synthetic_data/policies/access_permissions.tsv`. Denials are total: no chunks, no brief, no trace events beyond the denial log.

---

## Synthetic Slack data

`synthetic_slack/slack_updates.json` contains 9 Slack-style messages — 3 per opportunity.

They were **manually authored** (not LLM-generated) based on a close reading of the existing Gong transcripts and Salesforce records. LLM-generated "evidence" cannot be cited as grounded source — a brief that cites a Slack message invented by an LLM is hallucination in disguise.

Each message was written to add something genuinely new to the deal picture:

| Message | Opportunity | What it adds |
|---|---|---|
| SLACK-001 | OPP-1001 | Confirms Marco Devlin's migration owner matrix requirement (reinforces CALL-008 — raises confidence) |
| SLACK-002 | OPP-1001 | Surfaces a new board requirement for a "before and after" exception comparison — not in any Gong call |
| SLACK-003 | OPP-1001 | Dashboard export completion update |
| SLACK-004 | OPP-1002 | Reinforces proof closeout status from CALL-018 |
| SLACK-005 | OPP-1002 | Introduces close-date ambiguity (CIO says May, champion says June) |
| SLACK-006 | OPP-1002 | Both proof remediation items now resolved |
| SLACK-007 | OPP-1003 | Board cost ceiling and Darin Holt's 15%+ discount position |
| SLACK-008 | OPP-1003 | Deal Desk status: neither pricing scenario approved yet |
| SLACK-009 | OPP-1003 | Conflict: CDO may accept 10%, contradicting Holt's 15%+ — forces ambiguity flag |

OPP-1003 messages are `source_access_level: restricted` — only users with `can_view_restricted_account: true` can retrieve them.

In production this would be replaced by a **Slack Events API integration**: messages posted to account channels are ingested, embedded, and indexed in near-real-time, with `opportunity_id` derived from channel-to-opportunity mapping.

---

## Bonus features implemented

### Prompt injection defense (`src/prompt_injection.py`)

Retrieved text from Gong transcripts or Slack messages could contain adversarial instructions targeting the LLM. The injection scanner runs on every retrieved chunk before it reaches any agent prompt. It detects 8 attack classes (instruction override, persona hijack, prompt extraction, privilege escalation, jailbreak markers, fake system turns, code fence injection, exfiltration attempts) and replaces matched text with `[REDACTED: potential prompt injection]`. Clean text passes through unchanged. All detections are logged in the trace.

### Recency + reliability reranker (`src/rag/reranker.py`)

ChromaDB returns chunks ranked by cosine similarity only. A 12-month-old transcript with 0.91 cosine score would beat a last-week Slack message at 0.85 — even though the Slack message is more actionable for today's negotiation.

The reranker applies after retrieval:

```
final_score = cosine_similarity × recency_factor × reliability_weight

recency_factor  = exp(-0.003 × days_old)   # ~231-day half-life
reliability:  policies=1.0, pricing=0.9, gong=0.88, slack=0.70
```

Original cosine scores are preserved in chunk metadata for inspection.

### Guardrails (`src/guardrails.py`)

Post-generation scan of all recommended actions:
- **Customer-facing language** — regex catches offer/concession phrasing that would violate deal desk policy if sent directly to the customer
- **Hallucinated citations** — verifies every `[source=..., id=X]` in the action text corresponds to an actual retrieved chunk
- **Unsupported discount claims** — checks that any specific discount percentage in an action appears in the evidence

Violations don't block the pipeline — they escalate the flagged action to `needs_approval` and add it to the approval queue.

### Golden labels for eval regression (`eval/golden_labels.py`)

Known-correct values per opportunity (stakeholder names, roles, competitor, Slack citation IDs, approval categories). The eval pipeline checks these on every run to catch prompt regressions before they reach reviewers.

---

## Eval pipeline

```bash
# Run against saved artifacts (no API key needed)
python -m eval.runner --from-saved

# Run a single scenario live
python -m eval.runner --scenario 0   # OPP-1001
python -m eval.runner --scenario 2   # OPP-1003 restricted

# Run all scenarios live (uses API — ~$0.08 per run)
python -m eval.runner
```

The eval checks ~15 assertions per scenario: access control, brief structure, citations, stakeholder coverage, model routing, cost tracking, Slack evidence, guardrail triggers, and golden labels.

---

## Running the tests

```bash
python -m pytest tests/ -v
```

78 tests, all passing. Covers: permission model, approval flow, retriever (mocked ChromaDB), guardrails, prompt injection detection, and reranker scoring.

---

## Data sources

| Source | Location | How used |
|---|---|---|
| Salesforce accounts | `data/synthetic_data/salesforce/accounts.tsv` | Loaded deterministically by DealContextAgent |
| Salesforce opportunities | `data/synthetic_data/salesforce/opportunities.tsv` | Deal snapshot |
| Salesforce contacts | `data/synthetic_data/salesforce/contacts.tsv` | Stakeholder seed list |
| Gong call summaries | `data/synthetic_data/gong/gong_call_summaries.tsv` | Indexed in ChromaDB |
| Gong transcripts | `data/synthetic_data/gong/transcripts/*.md` | Chunked by speaker turn, indexed |
| Pricing notes | `data/synthetic_data/pricing/pricing_notes.tsv` | Sensitive — permission-gated |
| Deal Desk policy | `data/synthetic_data/policies/deal_desk_policy.md` | Policy chunks indexed |
| Access permissions | `data/synthetic_data/policies/access_permissions.tsv` | Source of truth for all access control |
| Synthetic Slack | `synthetic_slack/slack_updates.json` | Indexed in ChromaDB as `source_type: slack` |

---

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Your Anthropic API key — get one at console.anthropic.com | required |
| `ANTHROPIC_MODEL` | Model for the main synthesis step | `claude-sonnet-4-6` |
| `DATA_DIR` | Path to the synthetic data directory | `./data/synthetic_data` |
| `SLACK_DATA_PATH` | Path to the Slack JSON file | `./synthetic_slack/slack_updates.json` |
| `CHROMA_PERSIST_DIR` | Where ChromaDB stores its index | `./chroma_db` |

The two lighter agents (ConversationAgent, StakeholderAgent) use `claude-haiku-4-5` for cost efficiency. The NegotiationAgent uses the model set in `ANTHROPIC_MODEL`.

---

## Production path

This prototype uses local files and a local vector database. In production:

| Component | Prototype | Production |
|---|---|---|
| Orchestration | Pure Python Pipeline | LangGraph (built-in checkpointing, async multi-tenant execution) |
| CRM data | Local TSV files | Salesforce API via LangChain loaders |
| Call data | Local markdown files | Gong API |
| Slack data | Static JSON file | Slack Events API → ingested in near-real-time |
| Vector DB | Local ChromaDB | Pinecone or pgvector (managed, scalable) |
| Observability | Local TraceEvent JSON | OpenTelemetry → Datadog or Honeycomb (data stays on Cato infra) |
| Secrets | `.env` file | AWS Secrets Manager or Azure Key Vault |
| Auth | Static TSV | SSO / OAuth2 with role mapping |
| Infrastructure | Local process | Docker + Kubernetes |

**What does not change in production:**
- The 4-agent pipeline logic and order
- The 3-layer permission model
- The human-in-the-loop approval gate
- The RAG retrieval pattern (embed → store → semantic search → permission filter → rerank)
- The 9-section brief output format
- The cost-aware model routing (Haiku for extraction, Sonnet for synthesis)
- Guardrails, prompt injection defense, and golden-label eval assertions

> **Note on orchestration framework:** LangGraph was replaced with a pure Python `Pipeline` class because `langchain-core` ships a `uuid_utils` native extension (DLL) blocked by Windows Application Control policies on this dev machine. This restriction does not exist on Linux containers. On a standard Linux environment, the pure-Python class can be replaced with LangGraph in a one-to-one swap — the graph structure and node functions are identical.
