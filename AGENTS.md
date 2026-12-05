# Agents README — what runs today, and what the interaction agent needs

This is the agent-focused companion to [README.md](README.md). It answers three questions:

1. How does the current live workflow run, end to end?
2. Which agents exist today, where do they live, and what do they produce?
3. What files and inputs does the **interaction agent** need (the part being built)?

> Status check (as of this writing): the **incident monitoring agent** and the **journey
> intelligence agent** both exist and run. The **interaction agent** does **not** exist in this
> repo yet — only a leftover runtime artifact `data/live/interaction_memory.sqlite` from an
> earlier run. Everything below under "Interaction agent" is therefore a specification of what it
> needs, not a description of code that is present.

---

## 1. The current workflow

Two processes, one Kafka broker. The pipeline is Python 3.7 + TensorFlow; the web app is modern
Python 3.10+ with the road graph. They never import each other — they meet on Kafka and on the
shared `./data` volume.

```
TomTom API
   │  every 2 min (test cadence; model trained on 15 min)
   ▼
collect_tomtom ──► traffic.raw ──► [raw consumer: traffic-model] ──► DCRNN inference
                        │                                              │
                        │                                              ▼
                        │                                   traffic.predictions
                        │                                              │
            ┌───────────┼──────────────────────────────┬──────────────┤
            ▼           ▼                              ▼              ▼
   feature_aggregator  incident_agent          journey_agent    dashboard/HTTP API
   (traffic.features)  (traffic.congestion_events) (traffic.journey_events)
            │                  │                        │
            ▼                  ▼                        ▼
   data/live/features.json  data/live/incidents.json  data/live/journey_state.json
                                                        data/live/journey_switches.json
```

Everything above except the **journey agent** runs inside the `pipeline` service. The journey
agent (and the planned interaction agent) run inside the `webapp` service, because deciding
whether a better route exists needs the OSM road graph that only the web app has.

### Kafka topics

| Topic | Producer | Used by | Notes |
| --- | --- | --- | --- |
| `traffic.raw` | collector | model, feature agg, incident agent | one JSON reading per junction + a poll-complete marker |
| `traffic.predictions` | DCRNN engine | dashboard, feature agg, incident agent, journey agent | one envelope per poll, all horizons at once |
| `traffic.features` | feature aggregator | web app `/api/features` | area-wise aggregation per poll |
| `traffic.congestion_events` | incident agent | journey agent, web app `/api/incidents` | **compacted**; keyed by `event_id` |
| `traffic.journey_events` | journey agent | (consumers) | **compacted**; one decision per journey per poll |
| `traffic.congestions` | **to confirm** | — | see the warning below |

> **`traffic.congestions` vs `traffic.congestion_events`.** The repo declares and uses
> `traffic.congestion_events` (see [kafka_topics.py](file:///e:/SPA%20LAB/DCRNN/kafka_topics.py) and
> [docker-compose.yml](file:///e:/SPA%20LAB/DCRNN/docker-compose.yml)). If a teammate really did
> create a separate topic called `traffic.congestions`, it is **not** created by
> `docker-compose.yml`'s `kafka-init`, and nothing produces to it. Before the interaction agent
> consumes it, confirm which name is authoritative and, if `traffic.congestions` is the real one,
> add it to `kafka-init` and to `kafka_topics.py`.

### Consumer groups (each agent keeps its own offsets)

| Group | Topic | Owner |
| --- | --- | --- |
| `traffic-model` | traffic.raw | DCRNN raw consumer |
| `traffic-dashboard` | traffic.predictions | HTTP API |
| `traffic-features-raw` / `traffic-features` | traffic.raw / traffic.predictions | feature aggregator |
| `traffic-incidents-raw` / `traffic-incidents-predictions` | traffic.raw / traffic.predictions | incident agent |
| `traffic-journey` / `traffic-journey-incidents` | traffic.predictions / traffic.congestion_events | journey agent |

New agents must use **new group ids** so they never steal offsets from the ones above.

---

## 2. The three agents

### 2a. Incident monitoring agent — exists

- File: [incident_agent.py](file:///e:/SPA%20LAB/DCRNN/incident_agent.py) (runs in the pipeline).
- Inputs: `traffic.raw` + `traffic.predictions`, joined by `poll_id` on dedicated groups.
- Output: keyed updates to `traffic.congestion_events`; latest snapshot written to
  `data/live/incidents.json`; served at `GET /api/incidents`.
- It is a deterministic rule engine, **not** an LLM. Event states: `watch`, `active`,
  `recovering`, `resolved`. Event types: `forecast_congestion`, `observed_slowdown`,
  `congestion_build_up`.

### 2b. Journey intelligence agent — exists (Apoorva)

- Files: [webapp/journey_agent.py](file:///e:/SPA%20LAB/DCRNN/webapp/journey_agent.py),
  [webapp/journey_runtime.py](file:///e:/SPA%20LAB/DCRNN/webapp/journey_runtime.py),
  [webapp/journey_memory.py](file:///e:/SPA%20LAB/DCRNN/webapp/journey_memory.py),
  [webapp/journey_simulator.py](file:///e:/SPA%20LAB/DCRNN/webapp/journey_simulator.py).
- Inputs: `traffic.predictions` (group `traffic-journey`) and `traffic.congestion_events`
  (group `traffic-journey-incidents`); or, with no broker, it polls the model service over HTTP.
- Output: keyed decisions to `traffic.journey_events`; state in
  `data/live/journey_state.json`; switch ledger in `data/live/journey_switches.json`.
- No LLM either. Thresholds are named constants at the top of `journey_agent.py`.
- It is **HTTP-readable** — this is what the interaction agent should read from: `/api/journeys`,
  `/api/journey/{id}`, `/api/switches`, `/api/journey-runtime`.

### 2c. Interaction agent with the user — to be built (Ahibhruth)

This is the top-of-the-stack, user-facing agent. It subscribes to everything the two agents above
already produce and turns it into conversation / notifications. It should be built **last**, which
it is, so that it can read all the upstream files and topics without duplicating their logic.

**Design rule:** it is a *consumer*, not a re-computation. It must never re-derive congestion or
route decisions; it reads their published results.

#### Files required by the interaction agent

Read-only inputs it consumes (already produced, no code changes needed):

| Input | Where | Meaning |
| --- | --- | --- |
| `GET /api/incidents` | `data/live/incidents.json` (incident agent) | active/watch congestion events |
| `GET /api/journeys` | journey agent state | every watched journey + latest decision |
| `GET /api/journey/{id}` | journey agent | latest decision + last 5 decisions for one journey |
| `GET /api/switches` | `data/live/journey_switches.json` | reroutes taken, claimed vs realised gain |
| `GET /api/features` | `data/live/features.json` (feature aggregator) | area-wise speed/congestion |
| `GET /api/status` | model service `/health` | mode, readiness, horizons, freshness |
| `traffic.congestions` (Kafka) | broker | only if that topic is confirmed real; else use `/api/incidents` |
| `data/live/readings.csv` | model archive | latest per-junction current / free-flow speed |

Files to add (recommended layout, mirroring the journey agent's style):

```
webapp/
  interaction_agent/
    __init__.py
    agent.py          # orchestration: pull upstream state -> compose a reply/notification
    llm.py            # Amazon Bedrock client (boto3 bedrock-runtime)
    notifications.py  # NotificationManager: polls upstream APIs, emits proactive messages
    memory.py         # conversation/turn memory (the existing sqlite is interaction_memory.sqlite)
webapp/server.py      # add POST /api/chat (and GET /api/interaction-status)
requirements_webapp.txt  # add boto3
.env / docker-compose.yml  # add Bedrock creds + region + model id
```

Env vars for Amazon Bedrock mode (see section 4).

---

## 3. How to run — full stack vs. "just the agents"

### Option A — everything in Docker (live, needs a TomTom key)

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env                      # set TOMTOM_API_KEY

docker compose build webapp
docker compose run --rm --no-deps webapp python -m webapp.osm_graph   # once, needs internet
docker compose up --build -d
```

- Map/UI: http://localhost:8010
- Model service health: http://localhost:8001/health
- Logs: `docker compose logs -f pipeline webapp`

The first forecast arrives at the next 2-minute boundary. Until then `/api/incidents` and
`/api/features` return **503** — that is expected, not a bug.

### Option B — agents only, no Docker, no key (developing)

Use the stub model service. Everything runs in modern Python 3.10+; no Kafka, no TensorFlow.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_webapp.txt
python -m webapp.osm_graph                 # once, a few minutes, needs internet
```

Terminal 1 — fake forecasts on :8001:

```powershell
python dev_stub_model_service.py
```

Terminal 2 — web app + journey agent (+ interaction agent once built) on :8010:

```powershell
python run_webapp.py
```

In this mode the journey agent is **polling** the model service over HTTP instead of Kafka
(`GET /api/journey-runtime` shows `"kafka": false`), and decisions are not published to Kafka.

Which agents start with which command:

| Command | Starts |
| --- | --- |
| `python run_webapp.py` | web app + **journey agent** (+ **interaction agent** once built) |
| `python dev_stub_model_service.py` | stub forecasts only |
| `python start_pipeline.py` | model + collector + feature agg + **incident agent** (Python 3.7 + TF) |
| `docker compose up -d` | all of the above |

> There is **no standalone runner for the incident agent** today — it is wired only inside
> [start_pipeline.py](file:///e:/SPA%20LAB/DCRNN/start_pipeline.py). To exercise it you must run
> the pipeline (Docker, or `python start_pipeline.py` in the 3.7/TF env).

To make the stub jam different junctions and force a reroute to happen:

```powershell
python dev_stub_model_service.py --jam J017,J018 --jam-from 6
```

### Verifying things are alive

```powershell
curl http://localhost:8010/api/status
curl http://localhost:8010/api/incidents
curl http://localhost:8010/api/journeys
curl http://localhost:8010/api/switches
curl http://localhost:8010/api/journey-runtime
```

With the live stack, read topics directly:

```powershell
docker compose exec kafka kafka-topics --bootstrap-server kafka:29092 --list
docker compose exec kafka kafka-console-consumer --bootstrap-server kafka:29092 --topic traffic.congestion_events --from-beginning --max-messages 1
docker compose exec kafka kafka-console-consumer --bootstrap-server kafka:29092 --topic traffic.journey_events --from-beginning --max-messages 1
```

---

## 4. Amazon Bedrock mode (the interaction agent's LLM)

The interaction agent is the only agent that calls an LLM; the other two are deterministic. Use
Amazon Bedrock through `boto3` — no SDK lock-in beyond `boto3` itself.

`.env`:

```ini
# Amazon Bedrock
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20240620-v1:0
BEDROCK_MAX_TOKENS=1024
```

`docker-compose.yml` (webapp service, `environment:`) must forward the same keys, and
`requirements_webapp.txt` needs `boto3>=1.34`. Minimal call shape:

```python
import os, json, boto3

client = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"])

def ask(prompt: str, system: str = "") -> str:
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": int(os.environ.get("BEDROCK_MAX_TOKENS", "1024")),
        "system": system,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    }
    response = client.invoke_model(
        modelId=os.environ["BEDROCK_MODEL_ID"],
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    payload = json.loads(response["body"].read())
    return "".join(block.get("text", "") for block in payload.get("content", []))
```

Notes:

- **Always cap `max_tokens`.** The earlier attempt hit a provider TPM ceiling and raised HTTP 413;
  `BEDROCK_MAX_TOKENS` is the fix and keeps replies small.
- The interaction agent must **degrade gracefully** when an upstream call returns 503 (no incidents
  yet / pipeline not started). Log once and fall back to whatever data is available — do not crash
  the turn.
- Bedrock needs a region where the chosen model is enabled, plus IAM permission
  `bedrock:InvokeModel`. `ap-south-1` (Mumbai) suits a Bangalore deployment.

---

## 5. Quick answers

- **Are these 3 agents the right split?** Yes. Incident = network health, journey = one traveller's
  route, interaction = talking to that traveller. The dependency chain
  (network → journey → interaction) is one-directional, so building the interaction agent last,
  on top of the other two, is correct.
- **Where does the interaction agent run?** In the `webapp` process (same as the journey agent),
  started by `python run_webapp.py`, exposing `POST /api/chat`.
- **What must it read?** The HTTP APIs above (and/or `traffic.congestions` if that topic is
  confirmed). It should not touch Kafka topics the other agents already summarise into JSON files.
- **What is left over from before?** `data/live/interaction_memory.sqlite` — a runtime artifact.
  Deleting it just forgets conversation history.
