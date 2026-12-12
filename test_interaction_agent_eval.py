"""Independent evaluation suite for the conversational traffic assistant (User Interaction Agent).

This is a GENERALIZATION suite, not a fixture for particular wordings. The questions below are
deliberately UNSEEN phrasings -- they exercise semantic intent, dynamic tool selection, cross-agent
orchestration, grounding and follow-up context rather than a keyword table. Nothing was added to
production code to make a question here pass; if a question fails it is a real gap, not a missing
special case.

Everything runs offline: no live TomTom, no live Amazon Bedrock, no model service and no network.

  * the road network is a synthetic grid (the same idea as ``test_webapp_offline.py``),
  * the DCRNN forecast is a deterministic payload built from the real ``bangalore_traffic_spots.csv``
    table (the same 100 junctions the pipeline covers),
  * the incident / feature / journey snapshots are in-memory snapshots with real schema,
  * the "model" is a scripted provider that stands in for what Bedrock would do -- choose tools and
    phrase an answer -- so that the parts which must be correct WHATEVER the model is (the bounded
    tool loop, cross-agent data retrieval, grounding validation, fallbacks) are tested for real.

These are MOCKED tests. Verifying the same behaviour against live Amazon Bedrock and live TomTom is a
separate manual step, because the Bedrock account is not yet approved.

    python -m unittest test_interaction_agent_eval -v
"""
import json
import os
import sys
import unittest
from datetime import timedelta

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import networkx as nx
import pandas as pd

from webapp.interaction_agent import (InteractionAgent, InteractionConfig, LLMResponse,
                                      MockLLMProvider, ToolCall, build_default_registry)
from webapp.interaction_agent.agent import (DIAGNOSTIC_PREFIX, _compact_for_prompt,
                                            _areas_to_avoid_fallback,
                                            _fallback_response_supported,
                                            _has_unsupported_claim, _numeric_metric)
from webapp.interaction_agent.llm import BedrockConverseProvider, route_arguments
from webapp.interaction_agent.route_service import RouteService
from webapp.journey_memory import iso, utc_now
from webapp.osm_graph import SPOTS_PATH

SPOTS = pd.read_csv(SPOTS_PATH)
TS = "2026-11-28T10:00:00+05:30"


def fresh(offset_min=0):
    return iso(utc_now() - timedelta(minutes=offset_min))


# --------------------------------------------------------------------------- synthetic road network

def grid_graph(n=16):
    """A two-way synthetic main-road grid over the middle of Bangalore (0.01 deg ~ 1.1 km)."""
    import math
    graph = nx.DiGraph()
    for i in range(n):
        for j in range(n):
            graph.add_node(i * n + j, y=12.90 + i * 0.01, x=77.50 + j * 0.01)

    def metres(a, b):
        dy = (graph.nodes[a]["y"] - graph.nodes[b]["y"]) * 111000
        dx = (graph.nodes[a]["x"] - graph.nodes[b]["x"]) * 108000
        return math.hypot(dx, dy)

    for i in range(n):
        for j in range(n):
            a = i * n + j
            for di, dj in ((0, 1), (1, 0)):
                if i + di < n and j + dj < n:
                    b = (i + di) * n + j + dj
                    for u, v in ((a, b), (b, a)):
                        graph.add_edge(u, v, length=metres(a, b), name="Road %d-%d" % (a, b),
                                       highway="primary", geometry=None)
    return graph


GRID = grid_graph()
# Every monitored junction priced at a real free-flow speed, so a free-flow (no forecast) estimate
# still has a travel time instead of an unknown.
FULL_FREE_FLOW = {"J%03d" % (index + 1): 40.0 for index in range(len(SPOTS))}


def build_forecast(horizon_min=5, heavy_every=5):
    """A DCRNN forecast payload in the real node shape (heavy every Nth junction, like the pipeline)."""
    nodes = []
    for index, row in SPOTS.iterrows():
        heavy = index % heavy_every == 0
        nodes.append({
            "index": index, "junction_id": "J%03d" % (index + 1), "name": row["name"],
            "area": row["area"], "lat": float(row["lat"]), "lon": float(row["lon"]),
            "current_kmh": 30.0, "predicted_kmh": 10.0 if heavy else 40.0,
            "reference_kmh": 45.0, "free_flow_kmh": 45.0,
            "band": "heavy" if heavy else "free",
            "color": "#e74c3c" if heavy else "#2ecc71",
        })
    return {"horizon_min": horizon_min, "input_last_slot": fresh(6), "forecast_for": fresh(-horizon_min),
            "mode": "pipeline_test", "sensor_coverage_pct": 88.0, "warmup_steps": 1,
            "data_age_min": 1.5, "step_minutes": 2, "nodes": nodes}


HEALTH_READY = {"status": "ok", "ready": True, "mode": "pipeline_test", "step_minutes": 2,
                "horizons_min": [5, 10, 15], "sensor_coverage_pct": 88.0, "warmup_steps": 0}

JOURNEY_ID = "jr-eval0001"
JOURNEY = {
    "journey_id": JOURNEY_ID, "label": "Home to Office", "status": "active",
    "total_length_km": 14.2, "updated_at": fresh(),
    "decision": {"journey_id": JOURNEY_ID, "action": "hold", "progress_pct": 40.0, "remaining_km": 8.1,
                 "eta_min": 29.7, "baseline_eta_min": 25.7, "eta_delta_min": 4.0,
                 "remaining_eta_min": 17.2, "confidence": "high", "updated_at": fresh(),
                 "incidents_ahead": 0, "incident_ids": [],
                 "tool_calls": [{"tool": "check_incidents_on_route", "ok": True,
                                 "summary": "0 reported and 0 watched on the road ahead"}]},
}

# The same journey once it has finished: ``_journey_summary`` reads status/action "arrived" as
# ``journey_state == "completed"``. A completed journey must not leak into a later route enquiry.
COMPLETED_JOURNEY_ID = "jr-eval0002"
COMPLETED_JOURNEY = {
    "journey_id": COMPLETED_JOURNEY_ID, "label": "Airport run", "status": "arrived",
    "total_length_km": 32.0, "updated_at": fresh(),
    "decision": {"journey_id": COMPLETED_JOURNEY_ID, "action": "arrived", "progress_pct": 100.0,
                 "remaining_km": 0.0, "eta_min": 0.0, "baseline_eta_min": 38.0, "eta_delta_min": -3.0,
                 "remaining_eta_min": 0.0, "confidence": "high", "updated_at": fresh(),
                 "incidents_ahead": 0, "incident_ids": [],
                 "tool_calls": [{"tool": "check_incidents_on_route", "ok": True,
                                 "summary": "0 reported and 0 watched on the road ahead"}]},
}


class Holder(object):
    def __init__(self, value=None):
        self.value = value


class EvalSources(object):
    """In-memory read layer: incidents / features / journeys / health. No files, no HTTP."""

    def __init__(self, incidents=None, features=None, journeys=None, health=None, health_raises=False):
        self.incidents_holder = Holder(incidents)
        self.features_holder = Holder(features)
        self._journeys = journeys or []
        self._health = health
        self._health_raises = health_raises
        self.stale_after_min = 10.0
        self.model_service_url = "http://eval-model:8001"
        self.incidents_path = "incidents.json"
        self.features_path = "features.json"

    def incidents(self):
        return self.incidents_holder.value

    def features(self):
        return self.features_holder.value

    def journeys(self):
        return [dict(journey) for journey in self._journeys]

    def journey(self, journey_id):
        for journey in self._journeys:
            if journey.get("journey_id") == journey_id:
                return dict(journey)
        return None

    def switches(self, journey_id=None):
        return []

    def system_health(self):
        if self._health_raises:
            return None
        return self._health

    def source_available(self, path):
        if path == self.incidents_path:
            return self.incidents_holder.value is not None
        if path == self.features_path:
            return self.features_holder.value is not None
        return False


class FakeJourneyAgent(object):
    """Accepts Agent 2's registration contract; records what was registered."""

    def __init__(self):
        self.registered = []

    def register(self, src, dst, horizon_min, segments, score, rank=1, label=None):
        self.registered.append({"src": src, "dst": dst, "horizon_min": horizon_min,
                                "rank": rank, "label": label, "score": score})
        return {"journey_id": JOURNEY_ID, "label": label,
                "baseline_eta_min": score.get("total_time_min"),
                "total_length_km": score.get("total_length_km")}


def make_service(sources, journey_agent=None, forecast=None, forecast_fetcher=None,
                 graph_provider=None, free_flow=None):
    """A RouteService over the synthetic graph, the real spots table and injected snapshots."""
    return RouteService(
        sources=sources,
        graph_provider=graph_provider or (lambda: GRID),
        spots_provider=lambda: SPOTS,
        forecast_fetcher=forecast_fetcher or (
            lambda horizon_min=None: forecast if forecast is not None
            else build_forecast(horizon_min or 5)),
        incidents_provider=sources.incidents,
        features_provider=sources.features,
        health_provider=sources.system_health,
        free_flow_provider=lambda: (free_flow if free_flow is not None else FULL_FREE_FLOW, TS),
        journey_agent=journey_agent,
    )


def make_agent(sources, service, provider=None, memory=None):
    config = InteractionConfig.from_env({"INTERACTION_MEMORY_DB_PATH": ":memory:"})
    return InteractionAgent(config=config, provider=provider or MockLLMProvider(),
                            registry=build_default_registry(sources, route_service=service),
                            memory=memory)


# --------------------------------------------------------------------------- scripted "models"

class FixedProvider(object):
    """A model that always returns the same text -- used to prove grounding rejects fabrications."""

    name = "fixed"

    def __init__(self, answer):
        self.answer_text = answer

    def converse(self, messages, tools, system="", context=None):
        return LLMResponse(text=self.answer_text)


class ScriptedBedrock(BedrockConverseProvider):
    """A ``BedrockConverseProvider`` whose replies are scripted.

    Because it IS a BedrockConverseProvider, the agent takes the Bedrock orchestration branch: it
    does NOT pre-fetch any source, it auto-pairs ``get_journeys`` with ``get_incidents`` and it
    enables the single grounding-retry. That lets the real Bedrock code path be exercised with no
    AWS client and no credentials.
    """

    name = "bedrock"

    def __init__(self, config, responses):
        super().__init__(config)
        self._responses = list(responses)
        self.calls = []

    def converse(self, messages, tools, system="", context=None):
        self.calls.append({"messages": list(messages), "system": system, "context": context})
        return self._responses.pop(0)

    def tool_results(self):
        """Every tool-result message the model was shown, across all its calls."""
        results = []
        for call in self.calls:
            for message in call["messages"]:
                if message.get("role") == "tool":
                    results.append(message)
        return results


def bedrock_config():
    return InteractionConfig.from_env({})


# --------------------------------------------------------------------------- fixtures shared

def fresh_incident(event_id="evt-eval-1", area="Silk Board", anchor="J001", severity="heavy",
                   affected=None):
    return {"event_id": event_id, "event_type": "congestion", "status": "active", "severity": severity,
            "area": area, "anchor_junction_id": anchor, "anchor_name": area + " Junction",
            "affected_junction_ids": affected or [anchor], "affected_junction_count": 1,
            "avg_current_speed_kmh": 8.5, "avg_free_flow_speed_kmh": 45.0, "avg_predicted_speed_kmh": 7.0,
            "forecast_horizon_min": 5, "updated_at": fresh()}


def incident_snapshot(events):
    return {"record_type": "incident_snapshot", "schema_version": 1, "poll_id": "poll-eval",
            "timestamp": fresh(), "made_at": fresh(), "active_events": list(events),
            "recent_resolved": []}


def feature_snapshot(areas):
    return {"made_at": fresh(), "step_minutes": 2, "areas": list(areas)}


def feature_area(area="Jayanagar", level="heavy", observed=12.0, predicted=8.0, free_flow=40.0):
    return {"area": area, "overall_congestion_level": level, "avg_current_speed_kmh": observed,
            "avg_free_flow_speed_kmh": free_flow, "avg_predicted_speed_kmh": predicted,
            "avg_delay_min_per_km": 2.4, "reporting_junction_count": 18, "total_junction_count": 20,
            "sensor_coverage_pct": 90.0}


RVC = "RV College of Engineering"
SILK_BOARD = "Silk Board Junction"


# --------------------------------------------------------------------------- 1. location resolve

class TestLocationResolution(unittest.TestCase):
    """Agent 3 must turn informal Bangalore place references into real coordinates."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY)
        self.service = make_service(self.sources)

    def test_abbreviation_and_misspelling_resolve_to_real_places(self):
        self.assertEqual(self.service.resolve("rvce")[0]["name"], RVC)
        matches = self.service.resolve("silk bord")
        self.assertTrue(matches, "a common misspelling should still resolve")
        self.assertIn("Silk Board", matches[0]["name"])

    def test_resolve_location_tool_reports_candidates(self):
        registry = build_default_registry(self.sources, route_service=self.service)
        result = registry.call("resolve_location", {"query": "silkboard"})
        self.assertEqual(result["availability"], "live")
        self.assertIn("Silk Board", result["headline"])

    def test_unknown_place_is_reported_not_invented(self):
        result = build_default_registry(self.sources, route_service=self.service).call(
            "resolve_location", {"query": "Zzyzx Nowhereville"})
        self.assertEqual(result["availability"], "missing")
        self.assertIn("couldn't find", result["headline"].lower())

    def test_ambiguous_place_asks_which_one(self):
        spots = pd.DataFrame([
            {"name": "Clean Origin", "area": "North", "lat": 12.92, "lon": 77.50},
            {"name": "Silk Board Junction", "area": "South", "lat": 12.917, "lon": 77.623},
            {"name": "Silk Board Road", "area": "South", "lat": 12.918, "lon": 77.622},
        ])
        service = RouteService(sources=self.sources, graph_provider=lambda: GRID,
                               spots_provider=lambda: spots,
                               forecast_fetcher=lambda horizon_min=None: build_forecast(5))
        result = service.plan("Clean Origin", "silk board")
        self.assertEqual(result["availability"], "empty")
        self.assertIn("not sure which", result["headline"].lower())


# --------------------------------------------------------------------------- 2. route + ETA

class TestRouteAndEta(unittest.TestCase):
    """An ETA must work for a route that was never selected on the dashboard."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY)
        self.service = make_service(self.sources)
        self.registry = build_default_registry(self.sources, route_service=self.service)

    def test_eta_between_two_places_needs_no_dashboard_journey(self):
        result = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "live")
        data = result["data"]
        self.assertEqual(data["basis"], "traffic_aware")
        self.assertIsInstance(data["eta_min"], (int, float))
        self.assertGreater(data["eta_min"], 0)
        self.assertTrue(data["fastest_rank"])
        self.assertIn("km", result["headline"])
        self.assertIn(RVC, result["headline"])
        self.assertIn(SILK_BOARD, result["headline"])

    def test_route_estimate_never_starts_monitoring(self):
        agent = FakeJourneyAgent()
        service = make_service(self.sources, journey_agent=agent)
        result = build_default_registry(self.sources, route_service=service).call(
            "plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertFalse(result["data"]["monitoring_started"])
        self.assertEqual(agent.registered, [])

    def test_alternatives_are_compared_against_the_fastest(self):
        result = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        routes = result["data"]["routes"]
        self.assertGreaterEqual(len(routes), 1)
        etas = [route["eta_min"] for route in routes]
        self.assertEqual(etas, sorted(etas), "routes must be ranked by ETA")
        for route in routes[1:]:
            self.assertIsNotNone(route["gain_min"])
            self.assertGreaterEqual(route["gain_min"], 0)

    def test_missing_origin_is_reported_not_guessed(self):
        result = self.registry.call("plan_route", {"origin": "Zzyzx Nowhereville",
                                                   "destination": SILK_BOARD})
        self.assertNotEqual(result["availability"], "live")
        self.assertIn("couldn't find", result["headline"].lower())

    def test_route_incidents_are_matched_onto_the_planned_route(self):
        """Agent 1's incidents are correlated with Agent 2's freshly planned route."""
        self.sources.incidents_holder.value = incident_snapshot([])
        clean = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        junction_ids = clean["data"]["routes"][0]["junction_ids"]
        self.assertTrue(junction_ids, "the planned route should pass monitored junctions")
        # An incident anchored on a junction the route actually passes must be correlated onto it.
        self.sources.incidents_holder.value = incident_snapshot([
            fresh_incident(area="On Route", anchor=junction_ids[0], affected=[junction_ids[0]])])
        result = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["data"]["route_incident_scope"], "fastest_route")
        self.assertGreaterEqual(result["data"]["incident_count"], 1)
        self.assertTrue(result["data"]["incidents"])


# --------------------------------------------------------------------------- 3. forecast + traffic

class TestForecastAndTraffic(unittest.TestCase):
    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY, features=feature_snapshot([feature_area()]))
        self.service = make_service(self.sources)
        self.registry = build_default_registry(self.sources, route_service=self.service)

    def test_forecast_at_a_supported_horizon(self):
        result = self.registry.call("get_traffic_forecast", {"place": "Jayanagar", "horizon_min": 5})
        self.assertEqual(result["availability"], "live")
        self.assertEqual(result["data"]["horizon_min"], 5)
        self.assertIsNotNone(result["data"]["forecast"])

    def test_unsupported_horizon_is_reported_not_invented(self):
        result = self.registry.call("get_traffic_forecast", {"place": "Jayanagar", "horizon_min": 90})
        self.assertEqual(result["availability"], "unavailable")
        self.assertIn("forecast", result["headline"].lower())
        self.assertIn("90", result["headline"])
        self.assertEqual(result["data"]["horizons_min"], [5, 10, 15])

    def test_city_wide_forecast_summary(self):
        result = self.registry.call("get_traffic_forecast", {"horizon_min": 10})
        self.assertEqual(result["availability"], "live")
        self.assertIn("city-wide", result["headline"].lower())

    def test_location_traffic_separates_observed_from_predicted(self):
        result = self.registry.call("get_location_traffic", {"place": "Jayanagar"})
        self.assertEqual(result["availability"], "live")
        figures = result["data"]["area_figures"]
        self.assertEqual(figures["avg_current_speed_kmh"], 12.0)
        self.assertEqual(figures["avg_predicted_speed_kmh"], 8.0)
        self.assertIn("observed TomTom", result["details"][0])
        self.assertIn("DCRNN forecast", result["details"][0])


# --------------------------------------------------------------------------- 4. avoid + departure

class TestAreasAndDeparture(unittest.TestCase):
    def setUp(self):
        self.sources = EvalSources(
            health=HEALTH_READY, features=feature_snapshot([feature_area(area="Koramangala")]),
            incidents=incident_snapshot([fresh_incident(area="Indiranagar", severity="heavy")]))
        self.service = make_service(self.sources)
        self.registry = build_default_registry(self.sources, route_service=self.service)

    def test_areas_to_avoid_uses_current_congestion_and_incidents(self):
        result = self.registry.call("get_areas_to_avoid")
        self.assertEqual(result["availability"], "live")
        self.assertIn("Koramangala", "\n".join(result["details"]))
        self.assertEqual(result["data"]["incidents_scope"], "citywide")

    def test_producer_severity_and_named_junctions_are_preserved_for_avoidance(self):
        events = [
            dict(fresh_incident(event_id="evt-high", area="Hebbal", severity="high"),
                 affected_junctions=[{"junction_id": "J001", "name": "Hebbal Flyover",
                                      "area": "Hebbal"}]),
            dict(fresh_incident(event_id="evt-moderate", area="Indiranagar",
                                severity="moderate"),
                 affected_junctions=[{"junction_id": "J006", "name": "100 Feet Road Junction",
                                      "area": "Indiranagar"}]),
            fresh_incident(event_id="evt-low", area="Jayanagar", severity="low"),
        ]
        self.sources.incidents_holder.value = incident_snapshot(events)
        result = self.registry.call("get_areas_to_avoid")
        incidents = result["data"]["incidents"]

        self.assertEqual(result["data"]["incident_count"], 3)
        self.assertEqual(result["data"]["severe_incident_count"], 1)
        self.assertEqual(result["data"]["moderate_incident_count"], 1)
        self.assertEqual([item["event_id"] for item in incidents],
                         ["evt-high", "evt-moderate"])
        self.assertEqual(incidents[0]["severity_class"], "high")
        self.assertEqual(incidents[0]["affected_junctions"][0]["name"], "Hebbal Flyover")

        fallback = _areas_to_avoid_fallback(result)
        self.assertIn("Hebbal Flyover", fallback)
        self.assertIn("Hebbal", fallback)
        self.assertIn("high-severity", fallback)
        self.assertTrue(_fallback_response_supported(
            fallback, "Which areas or junctions should I avoid?",
            [result], allowed_tools=["get_areas_to_avoid"]))

    def test_avoidance_fallback_returns_structured_names_after_an_irrelevant_draft(self):
        event = dict(fresh_incident(area="Hebbal", severity="high"),
                     affected_junctions=[{"junction_id": "J001", "name": "Hebbal Flyover",
                                          "area": "Hebbal"}])
        self.sources.incidents_holder.value = incident_snapshot([event])
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("get_areas_to_avoid", {}, "avoid")]),
            LLMResponse(text="There are six roads to avoid."),
            LLMResponse(text="There are six roads to avoid."),
        ])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "Which areas or junctions should I avoid?")

        self.assertIn("Koramangala", reply.text)
        self.assertIn("Hebbal Flyover", reply.text)
        self.assertIn("high-severity", reply.text)
        self.assertNotIn("six roads", reply.text.lower())

    def test_departure_advice_is_bounded_by_available_horizons(self):
        result = self.registry.call("suggest_departure", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "live")
        self.assertEqual(result["data"]["horizons_min"], [5, 10, 15])
        self.assertIn("forecast only covers", result["headline"])
        self.assertEqual(result["data"]["departure_advice_scope"], "current_conditions_only")


# --------------------------------------------------------------------------- 5. monitoring gate

class TestMonitoringGate(unittest.TestCase):
    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY)
        self.journey_agent = FakeJourneyAgent()
        self.service = make_service(self.sources, journey_agent=self.journey_agent)
        self.registry = build_default_registry(self.sources, route_service=self.service)

    @staticmethod
    def _issued_code(provider):
        """The one-time confirmation code the monitoring tool returned to the model, if any."""
        for message in provider.tool_results():
            code = (message.get("result") or {}).get("data", {}).get("confirmation_code")
            if code:
                return code
        return None

    def test_monitoring_requires_confirmation_before_creating_anything(self):
        result = self.registry.call("start_journey_monitoring",
                                    {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "live")
        self.assertFalse(result["data"]["monitoring_started"])
        self.assertTrue(result["data"]["requires_confirmation"])
        self.assertTrue(result["data"]["confirmation_code"].startswith("CFM-"),
                        "the plan must carry a one-time confirmation code")
        self.assertIn(result["data"]["confirmation_code"], result["headline"])
        self.assertIn("reply with the code", result["headline"].lower())
        self.assertEqual(self.journey_agent.registered, [])

    def test_monitoring_registers_only_after_the_user_echoes_the_code(self):
        first = self.registry.call("start_journey_monitoring",
                                   {"origin": RVC, "destination": SILK_BOARD})
        code = first["data"]["confirmation_code"]
        self.assertEqual(self.journey_agent.registered, [])

        # The traveller echoes the code in their OWN message: this is the only thing that
        # authorises monitoring. It is recorded by the API boundary, never by model output.
        self.assertEqual(self.service.confirmations.confirm_from_message("please start %s" % code),
                         [code])
        second = self.registry.call("start_journey_monitoring",
                                    {"origin": RVC, "destination": SILK_BOARD,
                                     "confirmation_token": code})
        self.assertTrue(second["data"]["monitoring_started"])
        self.assertEqual(len(self.journey_agent.registered), 1)
        self.assertEqual(second["data"]["journey_id"], JOURNEY_ID)
        self.assertIn(RVC, self.journey_agent.registered[0]["label"])

    def test_the_model_cannot_confirm_by_passing_back_the_code_it_was_shown(self):
        # The model can see the code in the tool result, so it may try to authorise monitoring
        # itself by passing that code straight back. Without a user message echoing it, the code
        # is not confirmed and monitoring must NOT start.
        first = self.registry.call("start_journey_monitoring",
                                   {"origin": RVC, "destination": SILK_BOARD})
        code = first["data"]["confirmation_code"]
        attempt = self.registry.call("start_journey_monitoring",
                                     {"origin": RVC, "destination": SILK_BOARD,
                                      "confirmation_token": code})
        self.assertFalse(attempt["data"]["monitoring_started"])
        self.assertTrue(attempt["data"]["requires_confirmation"])
        self.assertEqual(self.journey_agent.registered, [])

    def test_a_confirmed_code_cannot_start_a_second_journey(self):
        first = self.registry.call("start_journey_monitoring",
                                   {"origin": RVC, "destination": SILK_BOARD})
        code = first["data"]["confirmation_code"]
        self.service.confirmations.confirm_from_message(code)
        self.registry.call("start_journey_monitoring",
                           {"origin": RVC, "destination": SILK_BOARD, "confirmation_token": code})
        self.assertEqual(len(self.journey_agent.registered), 1)
        # Replaying the same code must not register the journey a second time.
        replay = self.registry.call("start_journey_monitoring",
                                    {"origin": RVC, "destination": SILK_BOARD,
                                     "confirmation_token": code})
        self.assertFalse(replay["data"]["monitoring_started"])
        self.assertEqual(len(self.journey_agent.registered), 1)

    def test_monitoring_unavailable_without_a_journey_agent(self):
        service = make_service(self.sources, journey_agent=None)
        result = build_default_registry(self.sources, route_service=service).call(
            "start_journey_monitoring", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "unavailable")
        self.assertFalse(result["data"]["monitoring_started"])

    def test_agent_cannot_start_monitoring_on_its_own(self):
        # The gate is server-side: a model tool call that carries no traveller-echoed code only
        # produces a plan and registers nothing. The prompt cannot bypass the tool, so this is the
        # real guarantee.
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("start_journey_monitoring",
                                             {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
            LLMResponse(text="Shall I start monitoring this journey? Reply with the code to begin."),
        ])
        agent = make_agent(self.sources, self.service, provider=provider)
        reply = agent.answer("Start monitoring RV College to Silk Board")
        self.assertEqual(self.journey_agent.registered, [])
        self.assertIn("start_journey_monitoring", [call.name for call in reply.tool_calls])

    def test_agent_starts_monitoring_only_after_the_traveller_echoes_the_code(self):
        plan = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("start_journey_monitoring",
                                             {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
            LLMResponse(text="Reply with the code to start watching RV College to Silk Board."),
        ])
        make_agent(self.sources, self.service, provider=plan).answer(
            "Start monitoring RV College to Silk Board")
        self.assertEqual(self.journey_agent.registered, [])
        code = self._issued_code(plan)
        self.assertTrue(code and code.startswith("CFM-"), "the tool must issue a one-time code")

        # The traveller echoes the code; only now can the model's next call register the journey.
        self.service.confirmations.confirm_from_message("go ahead " + code)
        start = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("start_journey_monitoring",
                                             {"origin": RVC, "destination": SILK_BOARD,
                                              "confirmation_token": code}, "c1")]),
            LLMResponse(text="Monitoring started for RV College to Silk Board."),
        ])
        make_agent(self.sources, self.service, provider=start).answer("go ahead " + code)
        self.assertEqual(len(self.journey_agent.registered), 1)
        self.assertIn(RVC, self.journey_agent.registered[0]["label"])


# --------------------------------------------------------------------------- 6. grounding

class TestGroundingNewTools(unittest.TestCase):
    """The new tools must be at least as protected against fabrication as the original ones."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY, features=feature_snapshot([feature_area()]))
        self.service = make_service(self.sources)
        self.registry = build_default_registry(self.sources, route_service=self.service)

    def test_fabricated_eta_is_replaced_by_the_real_route_figure(self):
        agent = make_agent(self.sources, self.service,
                           provider=ScriptedBedrock(bedrock_config(), [
                               LLMResponse(tool_calls=[ToolCall(
                                   "plan_route", {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
                               LLMResponse(text="The trip takes 999 minutes."),
                               LLMResponse(text="It will actually take 1500 minutes."),
                           ]))
        real = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        reply = agent.answer("How long from RV College to Silk Board?")
        self.assertNotIn("999", reply.text)
        self.assertNotIn("1500", reply.text)
        self.assertIn(str(real["data"]["eta_min"]), reply.text)

    def test_observed_speed_cannot_be_reported_as_a_forecast(self):
        observed = feature_area()["avg_current_speed_kmh"]
        predicted = feature_area()["avg_predicted_speed_kmh"]
        agent = make_agent(self.sources, self.service,
                           provider=ScriptedBedrock(bedrock_config(), [
                               LLMResponse(tool_calls=[ToolCall(
                                   "get_location_traffic", {"place": "Jayanagar"}, "c1")]),
                               LLMResponse(text="Observed TomTom speed near Jayanagar is %s km/h."
                                                % predicted),
                               LLMResponse(text="Near Jayanagar the observed TomTom speed is %s km/h "
                                                "and the DCRNN forecast is %s km/h (heavy)."
                                                % (observed, predicted)),
                           ]))
        reply = agent.answer("How is the traffic around Jayanagar now?")
        self.assertEqual(reply.text,
                         "Near Jayanagar the observed TomTom speed is 12.0 km/h and the DCRNN forecast "
                         "is 8.0 km/h (heavy).")
        self.assertNotEqual(reply.text, "Observed TomTom speed near Jayanagar is 8.0 km/h.")

    def test_fastest_route_claim_needs_a_real_comparison(self):
        # With no route comparison in this turn, calling a route "fastest" must be rejected.
        self.assertTrue(_has_unsupported_claim(
            "That is the fastest route.", [self.registry.call("get_location_traffic",
                                                              {"place": "Jayanagar"})]))
        # A plan that actually compared alternatives DOES support it.
        plan = self.registry.call("plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertFalse(_has_unsupported_claim("Route 1 is the fastest option.", [plan]))

    def test_citywide_incident_count_is_not_reused_as_a_route_incident_count(self):
        # get_incidents is city-wide; a claim about incidents "ahead on your route" is not supported
        # by it alone.
        self.sources.incidents_holder.value = incident_snapshot([
            fresh_incident(), fresh_incident(event_id="evt-eval-2", area="Indiranagar", anchor="J006")])
        self.sources.features_holder.value = None
        incidents = self.registry.call("get_incidents")
        self.assertTrue(_has_unsupported_claim(
            "There are two incidents ahead on your route.", [incidents]))

    def test_grounded_fallback_activation_is_logged(self):
        agent = make_agent(self.sources, self.service,
                           provider=ScriptedBedrock(bedrock_config(), [
                               LLMResponse(tool_calls=[ToolCall(
                                   "plan_route", {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
                               LLMResponse(text="The trip takes 999 minutes."),
                               LLMResponse(text="I can't provide a verified duration."),
                           ]))
        with self.assertLogs("webapp.interaction_agent.agent", level="INFO") as logs:
            agent.answer("How long from RV College to Silk Board?")
        text = "\n".join(logs.output)
        self.assertTrue("Grounding rejected" in text or "Using grounded fallback" in text)

    def test_non_generic_fallback_explains_the_limitation(self):
        # A fabricated claim from the model must not collapse into a blank "I don't know".
        agent = make_agent(self.sources, self.service,
                           provider=ScriptedBedrock(bedrock_config(), [
                               LLMResponse(tool_calls=[ToolCall(
                                   "plan_route", {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
                               LLMResponse(text="The trip takes 999 minutes."),
                               LLMResponse(text="I can't provide a verified duration."),
                           ]))
        reply = agent.answer("How long from RV College to Silk Board?")
        self.assertTrue(reply.text.strip())
        self.assertNotIn("I don't have an answer for that right now", reply.text)


# --------------------------------------------------------------------------- 7. cross-agent flow

class TestCrossAgentOrchestration(unittest.TestCase):
    """Verify Agent 3 actually retrieves outputs from Agent 1 and Agent 2, not merely describes them."""

    def setUp(self):
        self.sources = EvalSources(
            health=HEALTH_READY,
            incidents=incident_snapshot([fresh_incident()]),
            features=feature_snapshot([feature_area()]),
            journeys=[JOURNEY])
        self.service = make_service(self.sources)

    def test_route_question_combines_routing_prediction_and_incidents(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall(
                "plan_route", {"origin": RVC, "destination": SILK_BOARD}, "c1")]),
            LLMResponse(tool_calls=[ToolCall("get_incidents", {}, "c2")]),
            LLMResponse(text="Here is the route, its ETA and the incidents the data shows."),
        ])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "What is my ETA from RV College of Engineering to Silk Board?")
        names = [call.name for call in reply.tool_calls]
        # Routing (Agent 2 / webapp.routing), prediction (DCRNN) and incidents (Agent 1) were all read.
        self.assertIn("plan_route", names)
        self.assertIn("get_incidents", names)
        seen = {(message["name"], message["result"].get("availability"))
                for message in provider.tool_results()}
        self.assertIn(("plan_route", "live"), seen)
        self.assertIn(("get_incidents", "live"), seen)

    def test_two_agent_outputs_reach_the_model_before_it_answers(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("get_journey", {"journey_id": JOURNEY_ID}, "c1")]),
            LLMResponse(text="Your journey is on hold; there is no route switch recommended."),
        ])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "How is my journey doing?")
        self.assertIn("get_journey", [call.name for call in reply.tool_calls])
        self.assertTrue(reply.text)

    def test_provider_failure_mid_turn_is_graceful(self):
        class Flaky(ScriptedBedrock):
            def converse(self, messages, tools, system="", context=None):
                raise RuntimeError("bedrock unreachable")

        reply = make_agent(self.sources, self.service, provider=Flaky(bedrock_config(), [])) \
            .answer("What is my ETA from RV College to Silk Board?")
        self.assertFalse(reply.ok)
        self.assertIn("can't reach", reply.text.lower())


class TestRelevance(unittest.TestCase):
    """The answer must address the actual question, not just dump whatever the tools returned."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY, journeys=[JOURNEY])
        self.service = make_service(self.sources)

    def test_am_i_running_late_compares_current_against_original_eta(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("get_journey", {"journey_id": JOURNEY_ID}, "c1")]),
            LLMResponse(text="You're running about 4 minutes behind: the current total ETA is 29.7 "
                             "minutes against a 25.7 minute baseline, with 17.2 minutes remaining."),
        ])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "Am I running late?")
        self.assertIn("4 minutes behind", reply.text)
        self.assertIn("29.7", reply.text)
        self.assertIn("25.7", reply.text)
        self.assertIn("17.2", reply.text)

    def test_general_traffic_question_can_be_answered_without_a_journey(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall("get_congestion_summary", {}, "c1")]),
            LLMResponse(text="Right now the city-wide picture is what the aggregator reports; "
                             "I can break down a specific area if you name one."),
        ])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "How bad is Bangalore traffic right now?")
        self.assertIn("get_congestion_summary", [call.name for call in reply.tool_calls])
        self.assertTrue(reply.text)

    def test_hedged_answer_about_another_location_is_still_irrelevant(self):
        sources = EvalSources(features=feature_snapshot([feature_area(area="Jayanagar")]),
                              health=HEALTH_READY)
        result = build_default_registry(
            sources, route_service=make_service(sources)).call(
                "get_location_traffic", {"place": "Jayanagar"})
        self.assertTrue(_has_unsupported_claim(
            "I can't confirm traffic near Jayanagar.",
            [result], question="How is traffic around Hebbal?"))

    def test_unrelated_location_speed_cannot_ground_the_requested_location(self):
        sources = EvalSources(features=feature_snapshot([feature_area(
            area="Jayanagar", observed=12.0)]), health=HEALTH_READY)
        result = build_default_registry(
            sources, route_service=make_service(sources)).call(
                "get_location_traffic", {"place": "Jayanagar"})
        self.assertTrue(_has_unsupported_claim(
            "Traffic around Hebbal is moving at 12 km/h.",
            [result], question="How is traffic around Hebbal?"))


# --------------------------------------------------------------------------- 8. conversation

class TestConversationContext(unittest.TestCase):
    """Follow-ups must reuse the locations and journeys already discussed."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY, journeys=[JOURNEY])
        self.service = make_service(self.sources)

    def test_locations_from_a_route_answer_are_remembered(self):
        agent = make_agent(self.sources, self.service)
        session = agent.new_session()
        agent.answer("What is my ETA from RV College of Engineering to Silk Board Junction?",
                     session_id=session)
        context = agent.memory.get_context(session)
        self.assertIn(RVC, context["places"])
        self.assertIn(SILK_BOARD, context["places"])

    def test_followup_sees_the_previous_locations(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(text="OK."),                       # first turn: plain answer, no tools
            LLMResponse(text="The alternative is a few minutes quicker."),
        ])
        agent = make_agent(self.sources, self.service, provider=provider)
        session = agent.new_session()
        # Seed the context exactly the way a route turn would.
        agent.memory.update_context(session, last_intent="journey", places=[RVC, SILK_BOARD])
        agent.answer("Is there a faster route?", session_id=session)
        self.assertIn(RVC, provider.calls[-1]["context"]["places"])
        self.assertIn(SILK_BOARD, provider.calls[-1]["context"]["places"])

    def test_new_location_replaces_unrelated_history_and_dashboard_journey_context(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall(
                "get_location_traffic", {"place": "Jayanagar"}, "location")]),
            LLMResponse(text="Traffic around Jayanagar is heavy."),
        ])
        agent = make_agent(self.sources, self.service, provider=provider)
        session = agent.new_session()
        agent.memory.update_context(
            session, last_intent="journey", places=[RVC, SILK_BOARD],
            journey_ids=[JOURNEY_ID], selected_journey_id=JOURNEY_ID)

        reply = agent.answer("How is traffic in Jayanagar?", session_id=session,
                             journey_id=JOURNEY_ID)

        self.assertEqual([call.name for call in reply.tool_calls], ["get_location_traffic"])
        context = provider.calls[0]["context"]
        self.assertEqual(context.get("places"), ["Jayanagar"])
        self.assertNotIn("selected_journey_id", context)
        self.assertNotIn(RVC, context.get("places", []))
        self.assertNotIn(SILK_BOARD, context.get("places", []))

    def test_mock_drives_a_from_to_route_question_without_a_dashboard_selection(self):
        reply = make_agent(self.sources, self.service, provider=MockLLMProvider()).answer(
            "how long will it take from rvce to silk bord?")
        self.assertEqual(reply.tool_calls[0].name, "plan_route")
        self.assertIn(RVC, reply.text)
        self.assertIn("Silk Board", reply.text)


# --------------------------------------------------------------------------- 9. unavailable data

class TestUnavailableData(unittest.TestCase):
    def test_forecast_down_still_gives_distance_and_a_labelled_free_flow_time(self):
        sources = EvalSources(health=HEALTH_READY)
        service = make_service(sources, forecast_fetcher=lambda horizon_min=None: None)
        result = build_default_registry(sources, route_service=service).call(
            "plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "empty")
        self.assertEqual(result["data"]["basis"], "free_flow")
        self.assertIsNotNone(result["data"]["total_length_km"])
        self.assertIsNotNone(result["data"]["forecast_unavailable_reason"])
        self.assertIn("free-flow", result["headline"].lower())

    def test_missing_incident_feed_does_not_block_a_route(self):
        sources = EvalSources(health=HEALTH_READY)          # no incidents published
        service = make_service(sources)
        result = build_default_registry(sources, route_service=service).call(
            "plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "live")
        self.assertEqual(result["data"]["incident_count"], 0)
        self.assertEqual(result["data"]["incidents"], [])

    def test_unbuilt_road_network_reports_the_operator_command(self):
        def no_graph():
            raise FileNotFoundError("bangalore_core.pkl missing")

        sources = EvalSources(health=HEALTH_READY)
        service = make_service(sources, graph_provider=no_graph)
        result = build_default_registry(sources, route_service=service).call(
            "plan_route", {"origin": RVC, "destination": SILK_BOARD})
        self.assertEqual(result["availability"], "unavailable")
        self.assertIn("python -m webapp.osm_graph", result["headline"])


# --------------------------------------------------------------------------- 10. selected journey

class TestSelectedJourneyContext(unittest.TestCase):
    """The journey selected on the dashboard must define 'my journey' for the turn."""

    def setUp(self):
        self.sources = EvalSources(health=HEALTH_READY, journeys=[JOURNEY])
        self.service = make_service(self.sources)

    def test_selected_journey_is_read_for_a_journey_question(self):
        agent = make_agent(self.sources, self.service)
        reply = agent.answer("What is the status of my journey?", journey_id=JOURNEY_ID)
        names = [call.name for call in reply.tool_calls]
        self.assertIn("get_journey", names)
        self.assertNotIn("get_journeys", names)     # the selection resolves the ambiguity
        used = next(call for call in reply.tool_calls if call.name == "get_journey")
        self.assertEqual(used.arguments.get("journey_id"), JOURNEY_ID)
        self.assertIn("Home to Office", reply.text)

    def test_explicit_route_takes_priority_over_the_selection(self):
        agent = make_agent(self.sources, self.service)
        reply = agent.answer("How long from RV College of Engineering to Silk Board Junction?",
                             journey_id=JOURNEY_ID)
        names = [call.name for call in reply.tool_calls]
        self.assertIn("plan_route", names)
        self.assertNotIn("get_journey", names)      # the selection was NOT injected
        self.assertNotIn("get_journeys", names)

    def test_selection_reaches_a_model_driven_provider_as_context_and_evidence(self):
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(text="Your Home to Office journey is active.")])
        reply = make_agent(self.sources, self.service, provider=provider).answer(
            "How is it going?", journey_id=JOURNEY_ID)
        # The model was told about the selection and handed its fresh evidence.
        self.assertEqual(provider.calls[0]["context"].get("selected_journey_id"), JOURNEY_ID)
        seen = {(message["name"], message["result"].get("availability"))
                for message in provider.tool_results()}
        self.assertIn(("get_journey", "live"), seen)
        self.assertEqual(reply.text, "Your Home to Office journey is active.")

    def test_a_stale_selection_is_ignored_when_the_message_names_its_own_journey(self):
        agent = make_agent(self.sources, self.service)
        reply = agent.answer("What about jr-deadbeef99?", journey_id=JOURNEY_ID)
        used = [call for call in reply.tool_calls if call.name == "get_journey"]
        self.assertTrue(used)
        self.assertEqual(used[0].arguments.get("journey_id"), "jr-deadbeef99")

    def test_one_chat_switches_topics_without_leaking_the_selected_journey(self):
        monitored = dict(JOURNEY, label="Kengeri to RV College",
                         origin="Kengeri", destination="RV College")
        areas = [feature_area(area=str(area), level="heavy")
                 for area in SPOTS["area"].dropna().unique()]
        sources = EvalSources(features=feature_snapshot(areas), journeys=[monitored],
                              health=HEALTH_READY)
        service = make_service(sources)
        agent = make_agent(sources, service)
        session = agent.new_session()

        journey_eta = agent.answer("What is my ETA?", session_id=session,
                                   journey_id=JOURNEY_ID)
        self.assertIn("get_journey", [call.name for call in journey_eta.tool_calls])
        self.assertIn("Kengeri to RV College", journey_eta.text)

        hebbal = agent.answer("What is the traffic at Hebbal?", session_id=session,
                              journey_id=JOURNEY_ID)
        self.assertIn("get_location_traffic", [call.name for call in hebbal.tool_calls])
        self.assertNotIn("get_journey", [call.name for call in hebbal.tool_calls])
        self.assertIn("Hebbal", hebbal.text)

        new_route = agent.answer(
            "Estimate a route from Silk Board Junction to Jayanagar.",
            session_id=session, journey_id=JOURNEY_ID)
        self.assertIn("plan_route", [call.name for call in new_route.tool_calls])
        self.assertNotIn("start_journey_monitoring",
                         [call.name for call in new_route.tool_calls])

        status = agent.answer("Is the traffic monitoring system running?",
                              session_id=session, journey_id=JOURNEY_ID)
        self.assertIn("get_system_status", [call.name for call in status.tool_calls])
        self.assertNotIn("get_journey", [call.name for call in status.tool_calls])

        returned = agent.answer("In my monitored journey, what is my ETA?",
                                session_id=session, journey_id=JOURNEY_ID)
        self.assertIn("get_journey", [call.name for call in returned.tool_calls])
        self.assertIn("Kengeri to RV College", returned.text)
        self.assertNotIn("Silk Board Junction to Jayanagar", returned.text)
        self.assertEqual(agent.memory.get_context(session).get("selected_journey_id"),
                         JOURNEY_ID)

    def test_completed_selected_journey_does_not_override_a_location_question(self):
        areas = [feature_area(area=str(area), level="moderate")
                 for area in SPOTS["area"].dropna().unique()]
        sources = EvalSources(features=feature_snapshot(areas),
                              journeys=[COMPLETED_JOURNEY], health=HEALTH_READY)
        service = make_service(sources)
        reply = make_agent(sources, service).answer(
            "How is traffic near Hebbal?", journey_id=COMPLETED_JOURNEY_ID)
        self.assertIn("get_location_traffic", [call.name for call in reply.tool_calls])
        self.assertNotIn("get_journey", [call.name for call in reply.tool_calls])
        self.assertNotIn("Airport run", reply.text)

    def test_bedrock_location_turn_is_not_seeded_with_selected_journey_context(self):
        areas = [feature_area(area=str(area), level="heavy")
                 for area in SPOTS["area"].dropna().unique()]
        sources = EvalSources(features=feature_snapshot(areas), journeys=[JOURNEY],
                              health=HEALTH_READY)
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall(
                name="get_location_traffic", arguments={"place": "Hebbal"}, id="location")]),
            LLMResponse(text="Traffic around Hebbal is heavy."),
        ])
        reply = make_agent(sources, make_service(sources), provider=provider).answer(
            "What is the traffic at Hebbal?", journey_id=JOURNEY_ID)
        self.assertEqual([call.name for call in reply.tool_calls], ["get_location_traffic"])
        self.assertNotIn("selected_journey_id", provider.calls[0]["context"] or {})
        self.assertIn("Hebbal", reply.text)

    def test_grounding_retry_retrieves_the_missing_location_evidence(self):
        areas = [feature_area(area=str(area), level="heavy")
                 for area in SPOTS["area"].dropna().unique()]
        sources = EvalSources(features=feature_snapshot(areas), journeys=[JOURNEY],
                              health=HEALTH_READY)
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(text="Traffic at Hebbal is heavy."),
            LLMResponse(tool_calls=[ToolCall(
                name="get_location_traffic", arguments={"place": "Hebbal"}, id="location")]),
            LLMResponse(text="Traffic around Hebbal is heavy."),
        ])
        reply = make_agent(sources, make_service(sources), provider=provider).answer(
            "What is the traffic at Hebbal?", journey_id=JOURNEY_ID)
        self.assertEqual(len(provider.calls), 3)
        self.assertEqual([call.name for call in reply.tool_calls], ["get_location_traffic"])
        self.assertIn("Hebbal", reply.text)
        self.assertNotIn("journey", reply.text.lower())

    def test_location_fallback_never_returns_an_unrelated_journey_result(self):
        sources = EvalSources(journeys=[JOURNEY], health=HEALTH_READY)
        provider = ScriptedBedrock(bedrock_config(), [
            LLMResponse(tool_calls=[ToolCall(
                name="get_journey", arguments={"journey_id": JOURNEY_ID}, id="journey")]),
            LLMResponse(text="Your journey has 17 minutes remaining."),
            LLMResponse(text="Your journey still has 17 minutes remaining."),
        ])
        reply = make_agent(sources, make_service(sources), provider=provider).answer(
            "What is the traffic at Hebbal?", journey_id=JOURNEY_ID)
        self.assertIn("traffic evidence", reply.text.lower())
        self.assertNotIn("journey", reply.text.lower())


# --------------------------------------------------------------------------- 11. capability surface

class TestCapabilitySurface(unittest.TestCase):
    def test_registry_exposes_every_capability_as_a_bedrock_toolspec(self):
        registry = build_default_registry(EvalSources(health=HEALTH_READY),
                                          route_service=make_service(EvalSources()))
        specs = {spec["toolSpec"]["name"] for spec in registry.specs()}
        self.assertEqual(specs, {
            "get_system_status", "get_incidents", "get_congestion_summary", "get_journeys",
            "get_journey", "get_route_recommendations", "resolve_location", "plan_route",
            "get_location_traffic", "get_traffic_forecast", "get_areas_to_avoid",
            "suggest_departure", "start_journey_monitoring"})
        for spec in registry.specs():
            self.assertIn("json", spec["toolSpec"]["inputSchema"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
