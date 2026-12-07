Agent 3 — User Interaction Agent
This guide supplements the main project README. The Interaction Agent uses Amazon Bedrock Converse and existing traffic, incident and journey data to answer questions, maintain conversation history and generate subscription-based notifications. It does not train DCRNN or calculate new routes independently.


1. Prerequisites
- Git, Docker Desktop with Compose, and a TomTom API key for live collection.
- AWS account with Bedrock model access and AWS CLI v2 for Bedrock mode.
- Python 3.11 recommended for local webapp development. Docker handles the separate pipeline Python environment.


2. Get the code
git clone --branch interagent https://github.com/AnjKal/Real-Time-Traffic-Congestion-Pred.git
cd Real-Time-Traffic-Congestion-Pred
For an existing clone, switch to interagent and pull from the team repository (use team or origin according to git remote -v). Preserve local changes before switching or pulling.
git switch interagent
git pull team interagent


3. Configure live traffic
If .env does not already exist, run:
Copy-Item .env.example .env
Set TOMTOM_API_KEY in .env to your own key. Keep .env private. The pipeline uses this key to collect traffic; the webapp reads the published data. Follow the main README for any required model/data assets.


4. Run with Docker (mock mode)
docker compose up -d --build
docker compose ps -a
Invoke-RestMethod http://localhost:8001/health
Wait until the model service reports ready: true. Open http://localhost:8010. Kafka, topic initialization, pipeline and webapp are managed by Compose. The default mock provider is deterministic and does not require AWS; it is not a general-purpose LLM. Live collection still requires TomTom access. Initial builds may take considerable time.


5. Enable Amazon Bedrock (real LLM)
Use your own AWS account and credentials. The tested model is Amazon Nova Lite (amazon.nova-lite-v1:0) in us-east-1. Verify model availability and account permissions. Prefer temporary credentials where practical. For local development, an IAM identity with the following narrowly scoped policy can invoke the tested model directly:
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"bedrock:InvokeModel","Resource":"arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"}]}
Configure your own AWS CLI profile (never use another teammate's keys):
aws configure --profile traffic-agent
aws sts get-caller-identity --profile traffic-agent
Use us-east-1 as the region for the tested configuration. If using temporary credentials or SSO, configure the corresponding credential provider; the static-profile Docker example below may need adaptation.

Create docker-compose.local.yml in the project root (this file is ignored by Git):
services:
  webapp:
    environment:
      INTERACTION_LLM_PROVIDER: bedrock
      AWS_PROFILE: traffic-agent
      AWS_REGION: us-east-1
      BEDROCK_MODEL_ID: amazon.nova-lite-v1:0
      AWS_SHARED_CREDENTIALS_FILE: /root/.aws/credentials
      AWS_CONFIG_FILE: /root/.aws/config
    volumes:
      - "${USERPROFILE}/.aws/credentials:/root/.aws/credentials:ro"
      - "${USERPROFILE}/.aws/config:/root/.aws/config:ro"
This Windows local-development example mounts AWS profile files read-only into the webapp container. It exposes other profiles in those files to that container as well; use dedicated credential files for better isolation. Never bake credentials into images or commit them.
docker compose -f docker-compose.yml -f docker-compose.local.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
Invoke-RestMethod http://localhost:8010/api/interaction/status | ConvertTo-Json -Depth 5
Confirm provider bedrock, then send a chat message to verify actual inference. Status alone does not prove AWS invocation succeeds. Bedrock and TomTom usage may incur charges.


6. Use the dashboard
Open http://localhost:8010. Open the chat panel and ask about current congestion, incidents or system status. To test journey questions, choose a source and destination, generate routes, select a route and start a journey. Journey movement is simulated; traffic collection is live when configured. Forecasts in pipeline-test mode are not validated accuracy claims.

Example questions: Which areas have heavy traffic? How much longer until I arrive? Am I running late? Are there incidents ahead? Would switching routes help?

Use the journey monitoring/subscription controls to receive notifications. The notification engine polls every 120 seconds by default and uses explicit subscriptions; a short simulated journey may finish before a polling cycle. Conversation history and notification state are stored in the ignored data/live/interaction_memory.sqlite database.


7. Architecture and API
The Interaction Agent retains all 13 existing tools and reads traffic through a configurable source:

| `INTERACTION_DATA_SOURCE_MODE` | Traffic behavior |
|---|---|
| `kafka_only` | Traffic observations, forecasts, area features and incidents come only from Kafka. Missing or stale Kafka data is reported as missing, stale or unavailable; snapshots and forecast HTTP responses are not substituted. Requires `KAFKA_BOOTSTRAP_SERVERS`. |
| `kafka_preferred` | Read Kafka first. JSON snapshots and the forecast endpoint are used only when `INTERACTION_KAFKA_SNAPSHOT_FALLBACK=true`; fallback data is labeled `snapshot_fallback` or `http_fallback` and retains its own freshness. |
| `snapshot` | Existing local regression mode (the default): incident/features/journey snapshots and the existing model-service forecast path remain available without Kafka. |

Compose sets `KAFKA_BOOTSTRAP_SERVERS` and runs the webapp in `kafka_preferred` mode with fallback disabled. For local configuration, set these environment variables on the webapp:

```powershell
$env:INTERACTION_DATA_SOURCE_MODE = "kafka_only"
$env:KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
```

Agent 3 subscribes to all five existing topics, each with a separate, process-unique group and `auto_offset_reset=earliest`, so retained messages rebuild an empty in-memory cache at startup:

| Topic | Agent 3 consumer group pattern | Tools using the data |
|---|---|---|
| `traffic.raw` | `interaction-agent-<instance>-raw` | `plan_route`, `suggest_departure`, `start_journey_monitoring` (observed/free-flow readings) |
| `traffic.predictions` | `interaction-agent-<instance>-predictions` | `get_location_traffic`, `get_traffic_forecast`, `plan_route`, `suggest_departure`, `start_journey_monitoring` |
| `traffic.features` | `interaction-agent-<instance>-features` | `get_congestion_summary`, `get_location_traffic`, `get_areas_to_avoid` |
| `traffic.congestion_events` | `interaction-agent-<instance>-congestion_events` | `get_incidents`, `get_location_traffic`, `get_areas_to_avoid`, `plan_route`, `start_journey_monitoring` |
| `traffic.journey_events` | `interaction-agent-<instance>-journey_events` | `get_journeys`, `get_journey`, `get_route_recommendations` (decision data only) |

All tools remain available: `get_incidents`, `get_congestion_summary`, `get_journeys`, `get_journey`, `get_route_recommendations`, `get_system_status`, `resolve_location`, `plan_route`, `get_location_traffic`, `get_traffic_forecast`, `get_areas_to_avoid`, `suggest_departure`, and `start_journey_monitoring`. The route tools continue to use local road-graph, map and geographical resources; Kafka supplies traffic inputs rather than route geometry. Journey events currently do **not** contain source/destination, full route details/geometry, or route-switch history. Agent 3 therefore retains supplemental `JourneyMemory` access for those fields and does not infer them from Kafka. No Agent 2 changes are required.

Bedrock continues to select tools and produce grounded answers; validation and fallback logic reduce unsupported claims. Notifications use the same configured `LiveDataSources`. The `/health` HTTP call remains an operational model-readiness check, not a traffic-data source in Kafka-only mode.

After starting the webapp using your chosen local runtime, verify mode, group IDs, per-topic connectivity, cache readiness, producer/record timestamps and provenance with:

```powershell
Invoke-RestMethod http://localhost:8010/api/interaction/status | ConvertTo-Json -Depth 8
```

For Kafka-only live testing, provide a reachable broker and let all five consumers rebuild state from retained records before testing traffic tools. `connected: true` denotes broker connectivity; check each topic's `cache_ready` and `freshness` before interpreting a tool result. To test offline without a broker, leave the mode at `snapshot` and run the test suites in Section 8. This status check makes no Bedrock inference.

Key endpoints:
Method	Endpoint
POST	/api/chat
POST	/api/interaction/session
GET/DELETE	/api/chat/history
GET	/api/notifications
GET	/api/notifications/unread-count
POST	/api/notifications/read
GET/POST	/api/subscriptions
DELETE	/api/subscriptions/{journey_id}
GET	/api/interaction/status


Session-scoped operations require the session ID and bearer token as defined by the API. Do not share tokens. The browser manages these for normal dashboard use.

Backend checks:
Invoke-RestMethod http://localhost:8010/api/journeys | ConvertTo-Json -Depth 10
Invoke-RestMethod http://localhost:8010/api/incidents | ConvertTo-Json -Depth 10
Invoke-RestMethod http://localhost:8010/api/switches | ConvertTo-Json -Depth 10

8. Local development and tests
From the project root, using a suitable Python environment:
python -m pip install -r requirements_webapp.txt
python -m pip install pytest
python -m unittest discover -s . -p "test_interaction_agent*.py" -q
python -m pytest test_webapp_offline.py test_stage2_features.py -q
The final handover recorded 355 passing Interaction Agent unittest tests; Copilot reported 375 passing tests in its combined regression run. The latest live smoke test still found response relevance issues. Intentional simulated exception logs in tests are expected when the suite ends with OK.

For offline development, run python dev_stub_model_service.py in one terminal and python run_webapp.py --port 8010 in another. Stop conflicting Docker services first. This does not provide a live traffic pipeline.

9. Maintenance and troubleshooting
- Model not ready: inspect docker compose logs -f pipeline and wait for initialization.
- Bedrock errors: check AWS profile, region, permissions, model access and credentials inside the container. Check docker compose logs --tail 100 webapp for safe grounding diagnostics.
- Missing/stale Kafka data: inspect `GET /api/interaction/status` for per-topic connection state, readiness, timestamps and freshness. In `kafka_only` mode missing data is not replaced; in `kafka_preferred` mode fallback must be explicitly enabled and is labeled. Do not treat stale data as current.
- After editing the TomTom key in .env, recreate the pipeline without rebuilding:
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --no-build --force-recreate --no-deps pipeline
- After changing webapp code or dependencies, rebuild the webapp:
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build --no-deps webapp
Use only the base Compose file in these commands if running without the local override. Stop services when not testing to avoid unnecessary API usage:
docker compose stop


10. Handover and known limitations
Core implementation, Bedrock invocation, live data integration and automated tests are in place. Remaining work: improve semantic tool selection and response relevance, investigate irrelevant grounding fallbacks and incomplete requests, verify numerical claims against contemporaneous snapshots, and complete live notification delivery/deduplication testing. The model can still produce imperfect answers; passing automated tests does not establish complete live reliability. Forecast horizons are limited to the published data (currently 2–24 minutes in the tested configuration). No guarantee of arrival time or road safety is provided.

This is a development setup, not a production security deployment. Session tokens have no expiry/rotation in the current implementation; production authentication, rate limiting and HTTPS require further work. Keep .env, docker-compose.local.yml, AWS credentials, runtime databases and temporary reports out of commits.