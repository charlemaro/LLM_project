# GenAI Sample Project (RAG + ETL + Agent)

Small project showing the skills from the Infosys GenAI job description. Each file is one step.

| File | What it does | JD skill covered |
|------|--------------|------------------|
| `config.yaml` | Single config: API key, model, settings | Configuration, security |
| `etl.py` | Read .txt -> clean -> chunk -> quality check -> SQLite | ETL, SQL, document processing, data quality |
| `search.py` | TF-IDF vectors + cosine similarity | Vector / semantic-style search |
| `rag.py` | Retrieve chunks, ask Claude via LangChain | RAG, LangChain, prompt engineering, LLM API |
| `agent.py` | LangGraph workflow with a routing decision | LangGraph, agent / workflow design |

## Run

1. Put your key in `config.yaml` (`anthropic_api_key`).
2. Install and run:

```
pip install -r requirements.txt
python etl.py
python rag.py "How many leave days do employees get?"
python agent.py "How many days can I work from home?"
python agent.py "What is the CEO's name?"
```

The last command finds nothing, so the agent skips the LLM call (no tokens used).

## Fewer tokens

- Cheapest model (Haiku), `max_tokens: 300`
- Only `top_k: 2` small chunks go to the LLM
- The agent skips the LLM when nothing relevant is found

## Limits (kept simple on purpose)

- Search uses TF-IDF (keyword-based), not neural embeddings. Swap in an embedding model later if needed.
- No cloud deployment, no knowledge graph.
