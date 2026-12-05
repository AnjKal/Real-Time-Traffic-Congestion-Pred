# Interaction Agent (Agent 3) — 8-Stage Overhaul: Implementation Report

Branch: `interagent` (unchanged working branch). No commit, push, Docker rebuild or paid AWS call
was performed. AWS credentials, region and the `amazon.nova-lite-v1:0` model are unchanged.

This report covers the full eight-stage architectural overhaul approved for the Interaction Agent,
including the exact test results, the verified server-side journey-monitoring confirmation gate,
remaining limitations and live-testing instructions.

---

## 1. What was changed, by stage

| Stage | Goal | Where | Outcome |
|-------|------|-------|---------|
| 1 | Selected-journey context | `webapp/interaction_agent/agent.py`, `prompts.py` | A dashboard-selected journey is carried as `selected_journey_id` context and resolved via `get_journey`; a typed origin+destination or journey id in the message always wins. |
| 2 | Output hygiene / fallback | `agent.py` | `strip_thinking_tags` removes Nova `<response>` / `<thinking>` wrappers (contents kept for answer wrappers, dropped for reasoning blocks); content-free fallback lines are de-duplicated and prefer a specific line over a generic notice. |
| 3 | Grounding redesign (accuracy **and** relevance) | `agent.py` (`_has_unsupported_claim`) | Rejects fabricated figures (accuracy) **and** content-free non-answers to real live-data questions (relevance), with rounding tolerance so "about 15 min" matches `14.8`. |
| 4 | Bounded corrective retry | `agent.py` | `GROUNDING_RETRY_LIMIT = 1`. A re-word retry fetches no new evidence and does **not** consume the tool-call budget, so rephrasing can never starve real orchestration. `MAX_STEPS` stays 6. |
| 5 | Semantic tool selection | `agent.py`, `prompts.py`, `llm.py` | For Bedrock the only up-front read is a fresh read of the *selected* journey; the model chooses the rest of its tools from their descriptions. No keyword routing or Q→A table exists for Bedrock. |
| 6 | Context memory persistence | `agent.py`, `memory.py`, `llm.py` | Selected journey persists across turns, is dropped when the journey is completed/expired/missing, `last_answer_grounded` is stored so a fallback cannot mislead a later turn, and tool results are never written to memory. |
| 7 | Structured diagnostics | `agent.py` | Exactly one greppable JSON line per turn, prefixed `interaction_turn`, with no question, answer, credential or session token. |
| 8 | Regression + confirmation + report | all test suites | Full suite green (437 tests); the server-side monitoring confirmation gate verified; this report. |

### Stage 7 diagnostic record schema

One JSON line per turn under the `interaction_turn` prefix:

```
session, provider, selected_journey, tools_chosen,
tools_run:[{tool, ok, availability}], steps, retries,
grounded_fallback, grounding_reasons[], provider_error,
stop_reason, usage, duration_ms
```

`grounding_reasons` records the rejection category (e.g. `unsupported_numeric_value`,
`current_claim_from_unavailable_source`), including corrective-retry rejections, so a failure can be
reconstructed from the logs. Diagnostics never raise: an unserialisable record degrades to a short
summary line.

---

## 2. Modified files

Production code:

- `webapp/interaction_agent/agent.py` (+536 / −… ) — orchestration loop, grounding, fallbacks, persistence, diagnostics.
- `webapp/interaction_agent/llm.py` (+6) — `_context_hint` flags a non-grounded previous turn.
- `webapp/interaction_agent/memory.py` (+8) — `update_context(..., remove=...)`.
- `webapp/interaction_agent/prompts.py` (+11) — semantic tool selection, journey/route and evidence guidance.
- `webapp/interaction_agent/tools.py` (+66) — journey/route/alternative state fields surfaced to the model.
- `webapp/interaction_api.py` (+23) — API wiring for the above.
- `webapp/templates/index.html` (+3) — chat elements kept clear of existing map controls.

Tests:

- `test_interaction_agent.py` (+84)
- `test_interaction_agent_bedrock.py` (+79)
- `test_interaction_agent_eval.py` (+76)
- `test_interaction_agent_grounding.py` (+230)
- `test_interaction_agent_memory.py` (+112)

> `webapp/interaction_agent/route_service.py` was **not** modified: the journey-monitoring
> confirmation gate already existed server-side and was verified (Section 4), not rewritten.

---

## 3. Exact regression results

Command (run from `e:\SPA LAB\DCRNN`):

```
python -m unittest test_interaction_agent_memory test_interaction_agent_grounding \
  test_interaction_agent test_interaction_agent_eval test_interaction_agent_bedrock \
  test_interaction_agent_api test_interaction_agent_notifications \
  test_interaction_agent_runtime test_interaction_agent_frontend test_webapp_offline
```

Result: **Ran 437 tests — OK** (33.7s).

Per-suite:

| Suite | Tests | Result |
|-------|------:|--------|
| `test_interaction_agent_memory` | 77 | OK |
| `test_interaction_agent_grounding` | 49 | OK |
| `test_interaction_agent` | 59 | OK |
| `test_interaction_agent_eval` | 42 | OK |
| `test_interaction_agent_bedrock` | 58 | OK |
| `test_interaction_agent_api` | 31 | OK |
| `test_interaction_agent_notifications` | 64 | OK |
| `test_interaction_agent_runtime` | 27 | OK |
| `test_interaction_agent_frontend` | 30 | OK |
| `test_webapp_offline` | 0 (pytest-style, not a unittest module) | n/a |

Stage 7 additions (new this stage):

- `test_interaction_agent.TestStructuredDiagnostics` (4 tests): one structured line per turn with the
  required fields; the selected journey is recorded; a provider failure is recorded
  (`provider_error=True`); the line never contains the question or the answer.
- `test_interaction_agent_bedrock.TestAgentLoopWithBedrock.test_a_corrective_retry_and_its_reason_are_recorded`
  and `...test_a_grounded_fallback_is_recorded`: retries and grounding-rejection categories are
  recorded, and fallback activation is flagged.

Stage 8 additions:

- `test_interaction_agent_eval.TestMonitoringGate.test_agent_cannot_start_monitoring_without_confirmation`
  and `...test_agent_starts_monitoring_only_when_the_model_confirms` (see Section 4).

All tests run fully offline — no AWS, Kafka, Docker, TensorFlow or network.

---

## 4. Server-side journey-monitoring confirmation — verified

The gate is enforced in the **service**, not in the prompt:

`webapp/interaction_agent/route_service.py` → `RouteService.start_monitoring(..., confirmed=False)`:

- Without `confirmed=True` it computes the route plan and returns
  `data={"monitoring_started": False, "requires_confirmation": True}` and **creates nothing**.
- It only registers a journey when `confirmed=True`, a `journey_agent.register` callable is present,
  and the chosen route's basis is `traffic_aware`.
- The tool `start_journey_monitoring` defaults `confirmed=False`, so a model that "decides" to start
  monitoring still cannot — the prompt cannot bypass the tool.

Verified by five tests in `test_interaction_agent_eval.TestMonitoringGate`:

- `test_monitoring_requires_confirmation_before_creating_anything` — plan only, nothing registered.
- `test_confirmed_monitoring_registers_into_the_journey_agent` — confirmed call registers exactly once.
- `test_monitoring_unavailable_without_a_journey_agent` — no journey agent ⇒ `unavailable`, nothing started.
- `test_agent_cannot_start_monitoring_without_confirmation` (new) — end-to-end through the agent: the
  model asking to monitor leaves the journey-agent registry empty.
- `test_agent_starts_monitoring_only_when_the_model_confirms` (new) — end-to-end: only a confirmed
  tool call registers a journey.

---

## 5. Remaining limitations

- **Live Bedrock is not exercised.** All Bedrock tests use a recording client / `Stubber`; they prove
  request shape and orchestration, not live inference. A real account is still required.
- **Live TomTom / DCRNN are not exercised** in the suite; the eval suite uses a synthetic grid and a
  deterministic forecast payload built from the real spots table.
- **Semantic tool selection depends on the model.** Grounding, the bounded loop, fallbacks and the
  monitoring gate are model-independent, but whether the model *chooses* the ideal tool for an
  unusual phrasing can only be judged against live Nova Lite.
- **`MAX_STEPS` remains 6 and was not raised.** A pathological multi-tool question could still hit the
  step limit; this is deliberate — the budget was left intact rather than inflated to mask
  orchestration cost.
- **Diagnostics log at INFO.** One line per turn; if log volume becomes a concern it can be filtered by
  the `interaction_turn` prefix without changing code.

---

## 6. Live testing instructions

1. Keep the existing AWS credentials/region; do not change the model (`amazon.nova-lite-v1:0`).
2. Start the app (PowerShell, from `e:\SPA LAB\DCRNN`):

   ```powershell
   $env:DCRNN_INTERACTION_PROVIDER = "bedrock"
   python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
   ```

3. Open the dashboard, select a journey, and ask follow-ups ("what's my ETA?", "why the delay?",
   "any incidents ahead?") to confirm selected-journey continuity.
4. Ask a route question that names both origin and destination (no dashboard selection) and confirm
   the agent plans the route rather than asking you to select one.
5. Ask to start monitoring, then confirm; verify nothing is registered until you explicitly say yes.
6. Watch the server log for the `interaction_turn` JSON line each turn and inspect
   `tools_run`, `grounding_reasons`, `grounded_fallback` and `stop_reason`/`usage`.
7. Run the offline regression any time:

   ```powershell
   python -m unittest test_interaction_agent_memory test_interaction_agent_grounding `
     test_interaction_agent test_interaction_agent_eval test_interaction_agent_bedrock `
     test_interaction_agent_api test_interaction_agent_notifications `
     test_interaction_agent_runtime test_interaction_agent_frontend
   ```

---

## 7. Verification (follow-up items 1–5)

Branch: `interagent`. No commits, pushes, Docker rebuilds, or AWS calls were made. AWS creds/model/region,
Kafka, DCRNN and Agents 1–2 were left unchanged. Changes were limited to the interaction agent, its API
seam, tests, and one logging line.

> Note: this section supersedes two earlier statements — item 2 replaces the old `confirmed=True`
> monitoring gate (section 5 / live-testing step 5), and item 5 gives the Docker Compose startup for the
> existing deployment in place of the standalone Uvicorn command shown in section 6.

### 7.1 Frontend `taSend()` sends the dashboard-selected `journey.id` on every chat request — CONFIRMED

Exact frontend-to-backend flow:

1. The selection is a single localStorage-backed object `journey = { id, rank, src, dst, horizon }`
   (`index.html` `storeJourney()` / `restoreJourney()`).
2. Every send attaches the id — `index.html` `taSend()`:

   ```javascript
   const body = { message };
   if (taSession && taSession.session_id) body.session_id = taSession.session_id;
   if (journey && journey.id) body.journey_id = journey.id;      // the dashboard selection
   const data = await taWithAuth(() => taApi("/api/chat", { method: "POST", body }));
   ```

3. Backend accepts it (`ChatRequest.journey_id`), shape-validates it (`_validated_journey_id`, drops a
   malformed value with a warning) and passes it to `agent.answer(..., journey_id=journey_id)`
   (`webapp/interaction_api.py`).
4. The agent carries it as `context["selected_journey_id"]`; `_required_tool_call` resolves "my journey"
   to `get_journey {journey_id: selected}` (`webapp/interaction_agent/agent.py`).

Tested with **two active journeys** (`default_sources` seeds `jr-ff466f71c8` and `jr-0011223344`), 4 new
tests in `test_interaction_agent_frontend.py::TestChatContract`:

- selection A then selection B are each honoured (the `get_journey` argument equals the selection);
- a journey id named **in the message** beats the selection;
- with two journeys and **no** selection, the agent lists (`get_journeys`) instead of guessing;
- a malformed id is ignored, not fatal.

Result: `test_interaction_agent_frontend.TestChatContract` → **12 tests, OK**.

### 7.2 Genuine backend-validated confirmation — IMPLEMENTED

The LLM can no longer authorise monitoring. The `confirmed` argument is removed; the tool now takes a
`confirmation_token`, and only a code the **traveller** echoes in their own message becomes usable.

- New `ConfirmationLedger` in `webapp/interaction_agent/route_service.py`: `issue()` mints a one-time
  `CFM-XXXXXX`; `confirm_from_message()` is the **only** confirm path and is driven by the inbound user
  message; `is_confirmed(code, fingerprint)` is true only if that exact code was user-echoed **and**
  matches the route fingerprint; `consume()` prevents replay; TTL 900 s.
- `start_monitoring(..., confirmation_token=...)` issues a code on the first (planning) call and starts
  monitoring only when `is_confirmed` passes.
- Tool schema/lambda updated in `webapp/interaction_agent/tools.py`; `build_default_registry(...,
  confirmations=...)`.
- The ledger is shared via `InteractionServices.confirmations`, and `chat()` records the echo before the
  turn runs (`webapp/interaction_api.py`).
- Prompt updated (`webapp/interaction_agent/prompts.py`): the model must present the plan, ask for the
  code, then pass it as `confirmation_token`.

Tests (`test_interaction_agent_eval.py::TestMonitoringGate`) — **7 tests, OK**, including the adversarial
ones:

- `test_the_model_cannot_confirm_by_passing_back_the_code_it_was_shown` — the model sees the code in the
  tool result and passes it straight back → **nothing registered**;
- `test_agent_starts_monitoring_only_after_the_traveller_echoes_the_code` — full agent-level loop through
  the ledger;
- `test_a_confirmed_code_cannot_start_a_second_journey` — replay blocked.

### 7.3 `test_webapp_offline.py` and `test_stage2_features.py` run separately — DONE

`test_webapp_offline.py` is **not** pytest-style (a custom `check()` harness with `t_*` functions and a
`main()`), so pytest collects 0 items; it must run via its own entrypoint. `test_stage2_features.py` is
genuine pytest-style.

| Command | Result |
|---|---|
| `python test_webapp_offline.py` | **ALL CHECKS PASSED** (4 checks) |
| `python -m pytest test_stage2_features.py -v` | **20 passed** (1 warning) |

### 7.4 `interaction_turn` diagnostics in Docker webapp logs — NOT visible; fixed

`uvicorn 0.30.1`'s `LOGGING_CONFIG` has **no `root` key** (verified), and the app never configured
logging, so `webapp.interaction_agent.agent` propagated to a root logger with no handlers → the
`logging.lastResort` sink at WARNING → the INFO `interaction_turn` line was **dropped**. (Unit tests passed
only because `assertLogs` installs its own handler.)

Minimal fix in `run_webapp.py`: `logging.basicConfig(level=logging.INFO)` before `uvicorn.run(...)`. This
adds a root handler; uvicorn's own loggers are unaffected (no duplication).

Verified end-to-end by running the real server (`python run_webapp.py --host 127.0.0.1 --port 8019`),
POSTing `/api/chat`, and reading the log:

```text
INFO:webapp.interaction_agent.agent:interaction_turn {"duration_ms": 99, "grounded_fallback": false,
"grounding_reasons": [], "provider": "mock", "provider_error": false, "retries": 0, "selected_journey": null,
"session": "cs-b52c799ae908", "steps": 1, "stop_reason": null, "tools_chosen": [], "tools_run": [], "usage": null}
INFO:     127.0.0.1:61593 - "POST /api/chat HTTP/1.1" 200 OK
```

### 7.5 Exact Docker Compose rebuild / startup commands (existing deployment)

Run from `e:\SPA LAB\DCRNN`. Only the webapp changed, so the webapp service is what needs rebuilding.

Rebuild + start the whole stack (mock mode, base compose):

```powershell
docker compose up -d --build
```

Rebuild **only** the webapp after webapp code/dependency changes:

```powershell
docker compose up -d --build --no-deps webapp
```

With Amazon Bedrock via the existing local override (`docker-compose.local.yml`):

```powershell
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build --no-deps webapp
```

View the diagnostics (item 4):

```powershell
docker compose logs -f webapp
```

These match the repo's own deployment docs (`README_agent.md`, `README.md`); no separate Uvicorn procedure
is introduced. For local offline use only: `python dev_stub_model_service.py` +
`python run_webapp.py --port 8010`.

### 7.6 Exact test results

| Suite | Command | Result |
|---|---|---|
| All interaction suites (documented discovery) | `python -m unittest discover -s . -p "test_interaction_agent*.py" -q` | **Ran 443 tests — OK** |
| Monitoring gate | `python -m unittest test_interaction_agent_eval.TestMonitoringGate -v` | **7 — OK** |
| Frontend chat contract | `python -m unittest test_interaction_agent_frontend.TestChatContract -v` | **12 — OK** |
| Web app offline | `python test_webapp_offline.py` | **ALL CHECKS PASSED** |
| Stage-2 features | `python -m pytest test_stage2_features.py -v` | **20 passed** |

The `RuntimeError: simulated upstream failure` line printed during the interaction run is an intentional
fixture in `test_interaction_agent_runtime`; the run ends **OK**.

Not run / not applicable: `test_predict_bangalore` and `test_pipeline_offline` fail at import with
`ModuleNotFoundError: No module named 'tensorflow'` — a pre-existing local-environment limitation (TF is
not installed here), unrelated to these changes and outside the webapp/interaction scope.

### 7.7 Files changed for this follow-up

- `webapp/interaction_agent/route_service.py`, `webapp/interaction_agent/tools.py`,
  `webapp/interaction_agent/__init__.py`, `webapp/interaction_api.py`,
  `webapp/interaction_agent/prompts.py` — confirmation ledger
- `run_webapp.py` — logging fix
- `test_interaction_agent_eval.py`, `test_interaction_agent_frontend.py` — tests
