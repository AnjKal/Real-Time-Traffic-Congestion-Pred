"""Grounding regressions using the producer snapshot contracts."""
import os
import tempfile
import unittest
from datetime import timedelta

from webapp.interaction_agent import (ConversationMemory, InteractionAgent, InteractionConfig,
                                      LLMResponse, LiveDataSources, MockLLMProvider,
                                      build_default_registry)
from webapp.interaction_agent.agent import (GroundingFact, _alternative_check_failed,
                                            _alternative_route_fallback, _has_unsupported_claim,
                                            _metric_facts_support, _numbers_match,
                                            _result_evidence, _tool_fallback,
                                            strip_thinking_tags)
from webapp.interaction_agent.tools import (get_incidents, get_journey, get_journeys,
                                            get_route_recommendations)
from webapp.journey_memory import iso, utc_now, write_json_atomic


JOURNEY_ID = "jr-a1b2c3d4e5"


def _journey_state(status="active", journey_id=JOURNEY_ID, incidents_ahead=0,
                   incident_ids=(), updated_at=None):
    now = updated_at or iso(utc_now())
    journey = {
        "journey_id": journey_id,
        "label": "Home to Office",
        "status": status,
        "updated_at": now,
        "total_length_km": 14.2,
        "baseline_eta_min": 25.7,
        "suggested": None,
        "switch_count": 0,
    }
    action = "arrived" if status == "arrived" else "hold"
    route_check = ([{"tool": "check_incidents_on_route", "ok": True,
                     "summary": "%s reported and 0 watched on the road ahead"
                     % incidents_ahead}] if status == "active" else [])
    decision = {
        "record_type": "journey_event",
        "schema_version": 1,
        "journey_id": journey_id,
        "status": status,
        "action": action,
        "updated_at": now,
        "eta_min": 25.7 if status == "active" else None,
        "remaining_eta_min": 17.2 if status == "active" else None,
        "baseline_eta_min": 25.7,
        "eta_delta_min": None,
        "achieved_total_min": 26.0 if status == "arrived" else None,
        "switch_count": 0,
        "incidents_ahead": incidents_ahead if status == "active" else None,
        "incident_ids": list(incident_ids),
        "tool_calls": route_check,
        "alternative": None,
    }
    return {"updated_at": now, "journeys": {journey_id: journey},
            "decisions": {journey_id: [decision]}}


class FixedProvider:
    name = "bedrock"

    def __init__(self, answer):
        self.answer_text = answer
        self.requests = []

    def converse(self, messages, tools, system="", context=None):
        self.requests.append({"messages": list(messages), "system": system, "context": context})
        return LLMResponse(text=self.answer_text)


class GroundingTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.live_dir = self.temp.name
        self.sources = LiveDataSources(
            live_dir=self.live_dir, stale_after_min=10.0,
            health_fetcher=lambda: {"ready": True, "mode": "pipeline_test",
                                    "horizons_min": [2, 14, 24], "warmup_steps": 1})

    def write(self, name, data):
        write_json_atomic(os.path.join(self.live_dir, name), data)

    def write_journeys(self, status="active"):
        self.write("journey_state.json", _journey_state(status))
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})

    def write_incidents(self, events):
        now = iso(utc_now())
        self.write("incidents.json", {
            "record_type": "incident_snapshot", "schema_version": 1,
            "made_at": now, "timestamp": now, "active_events": events,
            "recent_resolved": [],
        })

    def agent(self, provider=None, memory=None):
        config = InteractionConfig.from_env({"INTERACTION_MEMORY_DB_PATH": ":memory:"})
        return InteractionAgent(config=config, provider=provider or MockLLMProvider(),
                                registry=build_default_registry(self.sources), memory=memory)


class TestProducerSnapshotContracts(GroundingTestCase):
    def test_journey_tools_preserve_recorded_rationale_and_route_evaluation(self):
        state = _journey_state()
        decision = state["decisions"][JOURNEY_ID][0]
        decision.update({
            "eta_min": 29.7,
            "eta_delta_min": 4.0,
            "rationale": "Your route still holds: 17.2 min left, about 4 min later than "
                         "when you chose this route.",
            "evidence": ["no_alternative_saves_enough_to_be_worth_it"],
            "tool_calls": [
                {"tool": "score_current_route", "ok": True,
                 "summary": "17.2 min left; due +4.0 min against the promise"},
                {"tool": "check_incidents_on_route", "ok": True,
                 "summary": "0 reported and 0 watched on the road ahead"},
                {"tool": "find_alternatives", "ok": True,
                 "summary": "3 searched, 0 usable"},
            ],
        })
        self.write("journey_state.json", state)
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})

        journey = get_journeys(self.sources)["data"]["journeys"][0]
        self.assertEqual(journey["rationale"], decision["rationale"])
        self.assertEqual(journey["evidence"], decision["evidence"])
        self.assertEqual([item["tool"] for item in journey["evaluation"]],
                         ["score_current_route", "check_incidents_on_route",
                          "find_alternatives"])

        routes = get_route_recommendations(self.sources)
        self.assertEqual(routes["availability"], "live")
        route_decision = routes["data"]["decisions"][0]
        self.assertEqual(route_decision["rationale"], decision["rationale"])
        self.assertEqual(route_decision["eta_delta_min"], 4.0)
        self.assertEqual(route_decision["evaluation"][-1]["summary"], "3 searched, 0 usable")

    def test_grounding_accepts_delay_and_remaining_time_with_correct_metrics(self):
        self.write_journeys()
        state = _journey_state()
        decision = state["decisions"][JOURNEY_ID][0]
        decision.update({
            "eta_min": 29.7,
            "eta_delta_min": 4.0,
            "rationale": "Your route still holds: 17.2 min left, about 4 min later than "
                         "when you chose this route.",
        })
        self.write("journey_state.json", state)
        source = get_journeys(self.sources)
        answer = ("You're projected to arrive about 4 minutes later than promised, "
                  "with 17.2 minutes to go.")

        self.assertFalse(_has_unsupported_claim(answer, [source]))

    def test_grounding_rejection_logs_only_reason_and_tool_names(self):
        self.write_journeys()
        source = get_journeys(self.sources)
        with self.assertLogs("webapp.interaction_agent.agent", level="INFO") as logs:
            rejected = _has_unsupported_claim("The current ETA is 999 minutes.", [source])

        self.assertTrue(rejected)
        log_text = "\n".join(logs.output)
        self.assertIn("reason=unsupported_numeric_value", log_text)
        self.assertIn("get_journeys", log_text)
        self.assertNotIn("999", log_text)

    def test_grounded_fallback_uses_selected_source_not_all_tool_summaries(self):
        result = _tool_fallback([
            {"tool": "get_incidents", "ok": True, "availability": "live",
             "headline": "Three congestion events are open.",
             "details": ["First city-wide event.", "Second city-wide event."]},
            {"tool": "get_journeys", "ok": True, "availability": "stale",
             "headline": "Journey data is stale.",
             "details": ["A stale journey detail."]},
        ], ["get_incidents"])

        self.assertIn("Three congestion events are open.", result)
        self.assertIn("First city-wide event.", result)
        self.assertNotIn("Second city-wide event.", result)
        self.assertNotIn("stale", result.lower())

    def test_journey_fallback_uses_producer_rationale_instead_of_raw_summary(self):
        rationale = "Your route still holds: 17.2 min left, about 4 min later than promised."
        result = _tool_fallback([
            {"tool": "get_incidents", "ok": True, "availability": "live",
             "headline": "Six city-wide incidents are open."},
            {"tool": "get_journeys", "ok": True, "availability": "live",
             "data": {"journeys": [{
                 "journey_state": "active", "stale": False, "rationale": rationale,
             }]},
             "details": ["Raw journey summary with unrelated incident count."]},
        ], ["get_journeys"])

        self.assertEqual(result, rationale)

    def test_journey_fallback_does_not_repeat_unsupported_best_route_claim(self):
        result = _tool_fallback([{
            "tool": "get_journeys", "ok": True, "availability": "live",
            "data": {"journeys": [{
                "journey_state": "active", "stale": False,
                "rationale": "This route is the best way to the destination.",
            }]},
            "details": ["Home to Office: active, action hold"],
        }], ["get_journeys"])

        self.assertEqual(result, "Home to Office: active, action hold")
        self.assertNotIn("best", result.lower())

    def test_fallback_does_not_concatenate_several_tool_summaries(self):
        result = _tool_fallback([
            {"tool": "get_incidents", "ok": True, "availability": "live",
             "headline": "Three congestion events are open.",
             "details": ["First event."]},
            {"tool": "get_journeys", "ok": True, "availability": "live",
             "data": {"journeys": [{"journey_state": "active", "stale": False,
                                    "rationale": "Your route still holds."}]}},
        ], ["get_incidents", "get_journeys"])

        self.assertEqual(result, "Three congestion events are open. First event.")
        self.assertNotIn("route still holds", result)

    def test_fallback_prefers_a_specific_answer_over_a_generic_notice(self):
        result = _tool_fallback([
            {"tool": "get_incidents", "ok": True, "availability": "missing",
             "headline": "Incidents have not been published."},
            {"tool": "get_journeys", "ok": True, "availability": "live",
             "data": {"journeys": [{"journey_state": "active", "stale": False,
                                    "rationale": "Your route still holds."}]}},
        ], ["get_incidents", "get_journeys"])

        self.assertEqual(result, "Your route still holds.")

    def test_fallback_returns_a_generic_notice_when_that_is_all_there_is(self):
        result = _tool_fallback([
            {"tool": "get_journey", "ok": True, "availability": "stale",
             "data": {"journey": {"journey_state": "active", "stale": True}}},
        ], ["get_journey"])

        self.assertEqual(
            result, "The latest journey decision is stale, so I can't confirm current journey details.")

    def test_incident_snapshot_separates_observation_and_pipeline_test_forecast(self):
        now = iso(utc_now())
        event = {
            "event_id": "ce-J001-test",
            "event_type": "observed_slowdown",
            "status": "active",
            "severity": "moderate",
            "area": "Silk Board",
            "anchor_junction_id": "J001",
            "anchor_name": "Silk Board Junction",
            "affected_junction_ids": ["J001"],
            "affected_junction_count": 1,
            "avg_current_speed_kmh": 8.5,
            "avg_free_flow_speed_kmh": 45.0,
            "avg_predicted_speed_kmh": 7.0,
            "forecast_horizon_min": 15,
            "model_mode": "pipeline_test",
            "warmup_steps": 1,
            "forecast_used": True,
            "updated_at": now,
        }
        self.write("incidents.json", {
            "record_type": "incident_snapshot", "schema_version": 1, "poll_id": "poll-1",
            "timestamp": now, "made_at": now, "step_minutes": 2,
            "model_mode": "pipeline_test", "active_events": [event], "recent_resolved": [],
        })

        result = get_incidents(self.sources)
        self.assertEqual(result["availability"], "live")
        self.assertIn("observed TomTom speed", result["details"][0])
        self.assertIn("DCRNN forecast", result["details"][0])
        self.assertIn("pipeline-test", result["details"][0])
        self.assertEqual(result["data"]["events"][0]["warmup_steps"], 1)

    def test_completed_producer_journey_is_not_an_active_route_recommendation(self):
        self.write_journeys("arrived")

        result = get_journeys(self.sources)
        journey = result["data"]["journeys"][0]
        self.assertEqual(journey["journey_state"], "completed")
        self.assertEqual(journey["achieved_total_min"], 26.0)
        self.assertEqual(journey["baseline_eta_min"], 25.7)
        self.assertEqual(journey["switch_count"], 0)

        alternatives = get_route_recommendations(self.sources)
        self.assertEqual(alternatives["availability"], "empty")
        self.assertEqual(alternatives["data"]["recommendations"], [])
        self.assertEqual(alternatives["data"]["switch_count"], 0)

    def test_route_incident_and_eta_fields_are_preserved_with_distinct_scope(self):
        self.write_journeys()

        result = get_journeys(self.sources)
        journey = result["data"]["journeys"][0]

        self.assertEqual(journey["route_incident_state"], "current")
        self.assertEqual(journey["incidents_ahead"], 0)
        self.assertEqual(journey["incident_ids"], [])
        self.assertEqual(journey["total_eta_min"], 25.7)
        self.assertEqual(journey["remaining_eta_min"], 17.2)
        self.assertIn("route check: 0 reported", result["details"][0])

    def test_observed_speed_cannot_be_substituted_with_a_forecast_value(self):
        self.write("features.json", {
            "made_at": iso(utc_now()),
            "areas": [{
                "area": "Koramangala",
                "overall_congestion_level": "moderate",
                "avg_current_speed_kmh": 12.0,
                "avg_free_flow_speed_kmh": 40.0,
                "avg_predicted_speed_kmh": 10.0,
            }],
        })
        reply = self.agent(FixedProvider(
            "Observed TomTom speed in Koramangala is 10 km/h.")).answer(
                "What is the current speed in Koramangala?")

        self.assertNotIn("Observed TomTom speed in Koramangala is 10", reply.text)
        self.assertIn("observed TomTom 12.0 km/h", reply.text)
        self.assertIn("DCRNN forecast 10.0 km/h", reply.text)

    def test_system_readiness_claim_must_match_health_data(self):
        reply = self.agent(FixedProvider(
            "The prediction system is not ready.")).answer(
                "Is the prediction system running?")

        self.assertNotIn("not ready", reply.text.lower())
        self.assertIn("prediction system is running", reply.text.lower())

    def test_nonexistent_journey_id_is_not_presented_as_a_current_journey(self):
        self.write_journeys("arrived")

        result = get_journey(self.sources, "jr-deadbeef00")
        self.assertEqual(result["availability"], "missing")
        self.assertNotIn("journey", result["data"])
        self.assertEqual(result["data"]["requested_journey_id"], "jr-deadbeef00")
        self.assertEqual(result["data"]["snapshot_availability"], "live")

    def test_snapshot_without_a_valid_timestamp_is_unavailable_not_live(self):
        self.write("incidents.json", {"active_events": [], "recent_resolved": []})
        self.assertEqual(get_incidents(self.sources)["availability"], "unavailable")

    def test_missing_and_invalid_journey_snapshots_are_distinguished(self):
        self.assertEqual(get_journeys(self.sources)["availability"], "missing")
        self.write("journey_state.json", {"journeys": []})
        self.assertEqual(get_journeys(self.sources)["availability"], "unavailable")


class TestLiveGrounding(GroundingTestCase):
    def test_current_speed_question_fetches_a_fresh_traffic_snapshot(self):
        self.write("features.json", {"made_at": iso(utc_now()), "areas": []})
        reply = self.agent(FixedProvider("I've checked the latest traffic snapshot.")).answer(
            "What's the current speed?")

        self.assertEqual([call.name for call in reply.tool_calls], ["get_congestion_summary"])

    def test_each_request_reads_the_latest_producer_snapshot(self):
        self.write_journeys("active")
        agent = self.agent()

        active = agent.answer("What is the status of my journey?")
        self.assertIn("active", active.text.lower())

        self.write_journeys("arrived")
        arrived = agent.answer("What is the status of my journey?")
        self.assertIn("completed", arrived.text.lower())
        self.assertIn("26.0 min", arrived.text)
        self.assertNotIn("active", arrived.text.lower())

    def test_model_cannot_invent_journeys_delays_or_alternatives(self):
        self.write_journeys("arrived")
        provider = FixedProvider(
            "Two journeys are active. Journey jr-ffffffff is 10 minutes late; "
            "take the Outer Ring Road to save 8 minutes.")
        reply = self.agent(provider).answer("What is the status of my journey?")

        self.assertEqual([call.name for call in reply.tool_calls], ["get_journeys"])
        self.assertNotIn("jr-ffffffff", reply.text)
        self.assertNotIn("10 minutes", reply.text)
        self.assertNotIn("Outer Ring Road", reply.text)
        self.assertIn("completed", reply.text.lower())

    def test_stale_history_cannot_override_the_fresh_journey_snapshot(self):
        self.write_journeys("active")
        memory = ConversationMemory(db_path=":memory:", enabled=True)
        self.addCleanup(memory.close)
        session_id = memory.create_session()
        memory.add_message(session_id, "user", "What was my journey status?")
        memory.add_message(session_id, "assistant",
                           "There are two journeys; jr-deadbeef00 is 10 minutes late.")
        memory.update_context(session_id, last_intent="journey",
                              journey_ids=["jr-deadbeef00"])
        provider = FixedProvider("There are two journeys; jr-deadbeef00 is 10 minutes late.")
        reply = self.agent(provider, memory).answer(
            "What is the status of my journey?", session_id=session_id)

        self.assertEqual([call.name for call in reply.tool_calls], ["get_journeys"])
        self.assertNotIn("jr-deadbeef00", reply.text)
        self.assertNotIn("10 minutes", reply.text)
        self.assertIn("active", reply.text.lower())

    def test_city_incidents_cannot_be_misreported_as_incidents_ahead(self):
        self.write_incidents([
            {"event_id": "evt-city-1", "event_type": "congestion", "status": "active",
             "severity": "heavy", "area": "Indiranagar"},
            {"event_id": "evt-city-2", "event_type": "congestion", "status": "active",
             "severity": "moderate", "area": "Jayanagar"},
        ])
        self.write_journeys()
        provider = FixedProvider(
            "Yes, there are two high-severity traffic incidents ahead. "
            "One is in Indiranagar and one is in Jayanagar.")

        reply = self.agent(provider).answer("Any traffic incidents aahead of me?")

        self.assertEqual([call.name for call in reply.tool_calls],
                         ["get_incidents", "get_journeys"])
        self.assertIn("reports no active incidents ahead", reply.text)
        self.assertNotIn("Indiranagar", reply.text)
        self.assertNotIn("Jayanagar", reply.text)

    def test_route_incident_locations_require_a_matching_route_event_id(self):
        event = {"event_id": "evt-route", "event_type": "congestion", "status": "active",
                 "severity": "heavy", "area": "Silk Board"}
        self.write_incidents([event])
        self.write("journey_state.json", _journey_state(
            incidents_ahead=1, incident_ids=["evt-route"]))
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})
        answer = "One heavy incident is reported ahead on your route near Silk Board."

        reply = self.agent(FixedProvider(answer)).answer(
            "Could you check whether my route has a reported incident?")

        self.assertEqual(reply.text, answer)

    def test_contextual_followup_uses_fresh_route_evidence_not_old_history(self):
        self.write_incidents([
            {"event_id": "evt-city", "event_type": "congestion", "status": "active",
             "severity": "heavy", "area": "Indiranagar"},
        ])
        self.write_journeys()
        memory = ConversationMemory(db_path=":memory:", enabled=True)
        self.addCleanup(memory.close)
        session_id = memory.create_session()
        memory.add_message(session_id, "user", "Are there incidents ahead?")
        memory.add_message(session_id, "assistant",
                           "Two high-severity incidents are ahead in Indiranagar.")
        memory.update_context(session_id, last_intent="incidents", journey_ids=[JOURNEY_ID])

        reply = self.agent(FixedProvider(
            "Two high-severity incidents are ahead in Indiranagar."), memory).answer(
                "What about up ahead now?", session_id=session_id)

        self.assertEqual([call.name for call in reply.tool_calls],
                         ["get_incidents", "get_journeys"])
        self.assertIn("no active incidents ahead", reply.text)
        self.assertNotIn("Indiranagar", reply.text)

    def test_multiple_active_journeys_trigger_route_clarification(self):
        first = _journey_state()
        second = _journey_state(journey_id="jr-abcdef0123")
        first["journeys"].update(second["journeys"])
        first["decisions"].update(second["decisions"])
        self.write("journey_state.json", first)
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})
        self.write_incidents([])

        reply = self.agent(FixedProvider("There are no incidents ahead on your route.")).answer(
            "Are there any incidents ahead?")

        self.assertIn("multiple active journeys", reply.text.lower())
        self.assertIn("which journey", reply.text.lower())

    def test_stale_route_incident_claim_uses_one_stale_warning(self):
        old_stamp = iso(utc_now() - timedelta(minutes=45))
        self.write("journey_state.json", _journey_state(updated_at=old_stamp))
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})
        self.write_incidents([])
        provider = FixedProvider(
            "The journey data is stale. There is one incident ahead. The data is stale.")

        reply = self.agent(provider).answer("Any incidents ahead?")

        self.assertEqual(reply.text.count("stale"), 1)
        self.assertIn("can't confirm current incidents ahead", reply.text)

    def test_hold_decision_does_not_support_a_fastest_route_claim(self):
        self.write_journeys()

        for claim in ("Your current route is definitely the fastest.",
                      "Your current route is the best way to go."):
            with self.subTest(claim=claim):
                reply = self.agent(FixedProvider(claim)).answer("How is my route doing?")

                self.assertNotIn("fastest", reply.text.lower())
                self.assertNotIn("best way", reply.text.lower())
                self.assertIn("action hold", reply.text.lower())

    def test_total_and_remaining_eta_cannot_be_swapped(self):
        self.write_journeys()

        reply = self.agent(FixedProvider("The remaining ETA is 25.7 minutes.")).answer(
            "How long is left on my journey?")

        self.assertNotIn("remaining ETA is 25.7", reply.text)
        self.assertIn("total ETA 25.7 min", reply.text)
        self.assertIn("remaining ETA 17.2 min", reply.text)

    def test_route_incident_snapshot_is_refreshed_between_requests(self):
        self.write_incidents([])
        self.write_journeys()
        agent = self.agent(FixedProvider("There are no active incidents ahead."))

        first = agent.answer("Are there any traffic incidents ahead?")
        self.write("journey_state.json", _journey_state(
            incidents_ahead=1, incident_ids=["evt-new"]))
        second = agent.answer("Are there any traffic incidents ahead?")

        self.assertIn("no active incidents ahead", first.text)
        self.assertIn("reports 1 active incident ahead", second.text)

    def test_malformed_thinking_tags_are_removed_from_reply_and_memory(self):
        self.write_journeys("arrived")
        memory = ConversationMemory(db_path=":memory:", enabled=True)
        self.addCleanup(memory.close)
        provider = FixedProvider("Your journey is completed."
                                 "<ThInKiNg private>hidden reasoning about 999 minutes")
        agent = self.agent(provider, memory)
        session_id = agent.new_session()
        reply = agent.answer("What is the status of my journey?", session_id=session_id)

        self.assertEqual(reply.text, "Your journey is completed.")
        self.assertNotIn("thinking", memory.history(session_id)[-1]["content"].lower())
        self.assertNotIn("hidden reasoning", memory.history(session_id)[-1]["content"])
        self.assertEqual(strip_thinking_tags("Answer</thinking>"), "Answer")


class TestOutputHygiene(unittest.TestCase):
    """Nova reasons in <thinking> and may wrap the answer in <response>; only the answer survives."""

    def test_response_wrapper_is_removed_but_its_contents_are_kept(self):
        self.assertEqual(strip_thinking_tags("<response>Your journey is active.</response>"),
                         "Your journey is active.")

    def test_reasoning_block_is_dropped_and_the_wrapped_answer_is_kept(self):
        self.assertEqual(
            strip_thinking_tags("<thinking>hidden steps</thinking>"
                                "<response>Your ETA is 20 minutes.</response>"),
            "Your ETA is 20 minutes.")

    def test_unclosed_reasoning_block_removes_everything_after_it(self):
        self.assertEqual(strip_thinking_tags("Answer<thinking>and then some reasoning"),
                         "Answer")

    def test_stray_control_tag_is_removed(self):
        self.assertEqual(strip_thinking_tags("Answer</response>"), "Answer")


class TestGroundingToleranceAndRelevance(GroundingTestCase):
    """Stage 3: the grounding gate must tolerate rounding and must judge relevance, not only facts."""

    def test_rounding_a_reported_figure_is_accepted(self):
        self.write_journeys()
        source = get_journeys(self.sources)

        # 25.7 min said as "about 26 minutes", and 17.2 min said as "about 17 minutes remaining".
        self.assertFalse(_has_unsupported_claim(
            "The total ETA is about 26 minutes, with roughly 17 minutes remaining.", [source]))

    def test_a_materially_different_figure_is_still_rejected(self):
        self.write_journeys()
        source = get_journeys(self.sources)

        self.assertTrue(_has_unsupported_claim("The total ETA is 40 minutes.", [source]))
        self.assertTrue(_has_unsupported_claim("You have 45 minutes remaining.", [source]))

    def test_tolerance_is_near_not_exact(self):
        self.assertTrue(_numbers_match(26.0, 25.7))
        self.assertTrue(_numbers_match(17.0, 17.2))
        self.assertFalse(_numbers_match(40.0, 25.7))
        self.assertFalse(_numbers_match(45.0, 17.2))

    def test_structured_facts_carry_unit_scope_source_and_freshness(self):
        self.write_journeys()
        (_, _, _, _, _, _, _, facts) = _result_evidence([get_journeys(self.sources)])

        by_metric = {fact.metric: fact for fact in facts}
        self.assertIn("eta", by_metric)
        self.assertEqual(by_metric["eta"].unit, "min")
        self.assertEqual(by_metric["eta"].scope, "journey")
        self.assertEqual(by_metric["eta"].source, "get_journeys")
        self.assertTrue(by_metric["eta"].fresh)
        self.assertIsInstance(by_metric["eta"], GroundingFact)

    def test_generic_non_answer_to_a_real_question_is_rejected(self):
        self.write_journeys()
        source = get_journeys(self.sources)

        self.assertTrue(_has_unsupported_claim(
            "I can help you with traffic, journey and prediction questions.", [source],
            question="What is my ETA?"))

    def test_a_stated_limitation_is_still_a_relevant_answer(self):
        self.write_journeys()
        source = get_journeys(self.sources)

        self.assertFalse(_has_unsupported_claim(
            "I can't confirm the ETA right now.", [source], question="What is my ETA?"))

    def test_relevance_is_only_judged_when_the_question_is_supplied(self):
        self.write_journeys()
        source = get_journeys(self.sources)

        # Without a question (the pre-Stage-3 call shape) a content-free reply is not rejected.
        self.assertFalse(_has_unsupported_claim(
            "I can help you with traffic, journey and prediction questions.", [source]))

    def test_missing_journey_does_not_invalidate_live_location_traffic(self):
        missing_journey = {
            "tool": "get_journey", "ok": True, "availability": "missing",
            "data": {"requested_journey_id": JOURNEY_ID},
        }
        live_location = {
            "tool": "get_location_traffic", "ok": True, "availability": "live",
            "headline": "Here is the current traffic around Hebbal.",
            "details": ["Hebbal: heavy; observed TomTom speed 12 km/h."],
            "data": {"place": {"name": "Hebbal"},
                     "forecast": {"current_kmh": 12.0, "band": "heavy"}},
        }
        self.assertFalse(_has_unsupported_claim(
            "Traffic at Hebbal is heavy, with an observed speed of 12 km/h.",
            [missing_journey, live_location], question="What is the traffic at Hebbal?"))

    def test_location_answer_cannot_borrow_a_journey_eta(self):
        self.write_journeys()
        missing_journey = {
            "tool": "get_journey", "ok": True, "availability": "missing",
            "data": {"requested_journey_id": JOURNEY_ID},
        }
        live_location = {
            "tool": "get_location_traffic", "ok": True, "availability": "live",
            "headline": "Traffic near Hebbal is heavy.",
            "details": ["Observed TomTom speed 17.2 km/h."],
            "data": {"place": {"name": "Hebbal"}, "forecast": {"current_kmh": 17.2}},
        }
        self.assertTrue(_has_unsupported_claim(
            "Your monitored journey has 17.2 minutes remaining.",
            [missing_journey, live_location], question="What is the traffic at Hebbal?",
            selected_journey_id=JOURNEY_ID))
        live_journey = {
            "tool": "get_journey", "ok": True, "availability": "live",
            "data": {"journey": {"journey_id": JOURNEY_ID,
                                 "remaining_eta_min": 17.2}},
        }
        self.assertTrue(_has_unsupported_claim(
            "Traffic at Hebbal is heavy; your monitored journey has 17 minutes remaining.",
            [live_journey, live_location], question="What is the traffic at Hebbal?",
            selected_journey_id=JOURNEY_ID))

    def test_fallback_does_not_substitute_a_journey_for_location_traffic(self):
        journey = {
            "tool": "get_journey", "ok": True, "availability": "live",
            "headline": "Your monitored journey has 17.2 minutes remaining.",
            "data": {"journey": {"journey_id": JOURNEY_ID, "remaining_eta_min": 17.2}},
        }
        answer = _tool_fallback(
            [journey], ["get_location_traffic"], question="What is the traffic at Hebbal?")
        self.assertIn("traffic evidence", answer.lower())
        self.assertNotIn("journey", answer.lower())

    def test_journey_claims_are_bound_to_authoritative_id_and_endpoints(self):
        journey = {
            "tool": "get_journey", "ok": True, "availability": "live",
            "data": {"journey": {
                "journey_id": JOURNEY_ID, "journey_state": "active",
                "origin": "Kengeri", "destination": "RV College",
                "remaining_eta_min": 25.7,
            }},
        }
        question = "What is my monitored journey ETA?"
        self.assertFalse(_has_unsupported_claim(
            "Your monitored journey from Kengeri to RV College has about 26 minutes remaining.",
            [journey], question=question, selected_journey_id=JOURNEY_ID))
        self.assertTrue(_has_unsupported_claim(
            "Your monitored journey from RV College to Kengeri has about 26 minutes remaining.",
            [journey], question=question, selected_journey_id=JOURNEY_ID))

    def test_journey_endpoints_are_not_inferred_when_agent_two_does_not_publish_them(self):
        journey = {
            "tool": "get_journey", "ok": True, "availability": "live",
            "data": {"journey": {"journey_id": JOURNEY_ID, "journey_state": "active",
                                 "remaining_eta_min": 25.7}},
        }
        self.assertTrue(_has_unsupported_claim(
            "Your monitored journey from Kengeri to RV College has about 26 minutes remaining.",
            [journey], question="What is my monitored journey ETA?",
            selected_journey_id=JOURNEY_ID))
        self.assertTrue(_has_unsupported_claim(
            "Your monitored journey is Kengeri to RV College with about 26 minutes remaining.",
            [journey], question="What is my monitored journey ETA?",
            selected_journey_id=JOURNEY_ID))


class TestScopedIncidentForecastAndEtaGrounding(GroundingTestCase):
    def test_avoidance_contract_keeps_high_incident_severity_separate_from_heavy_area_band(self):
        now = iso(utc_now())
        event = {
            "event_id": "evt-high-avoidance", "event_type": "observed_slowdown",
            "status": "active", "severity": "high", "area": "Koramangala",
            "anchor_junction_id": "K-1", "anchor_name": "Koramangala Junction",
            "affected_junction_ids": ["K-1"], "affected_junction_count": 1,
            "avg_current_speed_kmh": 8.0, "avg_free_flow_speed_kmh": 40.0,
            "avg_predicted_speed_kmh": 7.0, "forecast_horizon_min": 15,
            "first_seen": now, "last_seen": now, "updated_at": now,
        }
        self.write("features.json", {
            "made_at": now,
            "areas": [{"area": "Koramangala", "overall_congestion_level": "heavy",
                       "avg_current_speed_kmh": 8.0, "avg_delay_min_per_km": 3.0}],
        })
        self.write_incidents([event])
        result = self.agent().registry.call("get_areas_to_avoid", {})
        self.assertEqual(result["data"]["heavy_areas"][0]["overall_congestion_level"], "heavy")
        self.assertEqual(result["data"]["incidents"][0]["severity_class"], "high")

        supported = _has_unsupported_claim(
            "Avoid Koramangala: the area is heavy and has one high-severity incident.",
            [result], question="Which areas should I avoid because of traffic?")
        self.assertFalse(supported)
        self.assertTrue(_has_unsupported_claim(
            "Avoid Koramangala: the area is heavy and has two high-severity incidents.",
            [result], question="Which areas should I avoid because of traffic?"))

    def test_producer_high_severity_value_supports_citywide_but_not_local_count(self):
        events = [
            dict(event_id="evt-high-1", status="active", severity="high",
                 severity_class="high", area="Koramangala",
                 anchor_junction_id="K-1", anchor_name="Koramangala Junction"),
            dict(event_id="evt-high-2", status="active", severity="high",
                 severity_class="high", area="Outer Ring Road",
                 anchor_junction_id="O-1", anchor_name="Outer Ring Road Junction"),
        ]
        city_result = {
            "tool": "get_incidents", "ok": True, "availability": "live",
            "headline": "2 active traffic incidents are open citywide.",
            "details": [], "data": {"scope": "citywide", "event_count": 2,
                                    "active_count": 2, "severe_incident_count": 2,
                                    "events": events},
        }
        self.assertFalse(_has_unsupported_claim(
            "There are 2 high-severity incidents citywide.",
            [city_result], question="How many high-severity incidents are open citywide?"))
        self.assertTrue(_has_unsupported_claim(
            "There are 2 high-severity incidents near Koramangala Junction.",
            [city_result], question="How many high-severity incidents are near Koramangala?"))

    def test_location_traffic_supports_named_area_and_junction_incident_counts(self):
        event = dict(event_id="evt-k-1", status="active", severity="high",
                     severity_class="high", area="Koramangala",
                     anchor_junction_id="K-1", anchor_name="Koramangala Junction")
        location_result = {
            "tool": "get_location_traffic", "ok": True, "availability": "live",
            "headline": "Traffic near Koramangala is heavy.",
            "details": ["1 high-severity incident is open near Koramangala Junction."],
            "data": {"place": {"name": "Koramangala", "area": "Koramangala"},
                     "incident_count": 1, "incidents": [event]},
        }

        supported = _has_unsupported_claim(
            "One high-severity incident is open near Koramangala Junction.",
            [location_result], question="Are there incidents near Koramangala?")
        self.assertFalse(supported)
        self.assertTrue(_has_unsupported_claim(
            "Two high-severity incidents are open near Koramangala Junction.",
            [location_result], question="Are there incidents near Koramangala?"))
        self.assertFalse(_has_unsupported_claim(
            "One incident is open in the Koramangala area.",
            [location_result], question="How many incidents are near Koramangala?"))

    def test_forecast_speed_is_bound_to_entity_and_horizon(self):
        location_result = {
            "tool": "get_location_traffic", "ok": True, "availability": "live",
            "headline": "Traffic near Jayanagar is being forecast.",
            "details": [],
            "data": {
                "place": {"name": "Jayanagar", "area": "Jayanagar"},
                "forecast": {
                    "horizons": [
                        {"horizon_min": 15, "junction_id": "J-15",
                         "name": "Jayanagar Junction", "predicted_kmh": 30},
                        {"horizon_min": 10, "junction_id": "J-10",
                         "name": "Second Jayanagar Junction", "predicted_kmh": 40},
                    ],
                },
            },
        }
        self.assertFalse(_has_unsupported_claim(
            "The forecast speed near Jayanagar is 30 km/h at +15 minutes.",
            [location_result], question="What is the 15-minute forecast speed around Jayanagar?"))
        self.assertTrue(_has_unsupported_claim(
            "The forecast speed near Jayanagar is 30 km/h at +10 minutes.",
            [location_result], question="What is the 15-minute forecast speed around Jayanagar?"))
        self.assertTrue(_has_unsupported_claim(
            "The forecast speed near Whitefield is 30 km/h at +15 minutes.",
            [location_result], question="What is the 15-minute forecast speed around Jayanagar?"))

    def test_numeric_speed_cannot_be_borrowed_from_a_different_named_entity(self):
        facts = [
            GroundingFact(metric="forecast_speed", value=31, unit="km/h",
                          scope="area", source="get_congestion_summary", fresh=True,
                          entity="Koramangala", entity_aliases=("Koramangala",),
                          horizon_min=15),
            GroundingFact(metric="forecast_speed", value=31, unit="km/h",
                          scope="area", source="get_congestion_summary", fresh=True,
                          entity="Whitefield", entity_aliases=("Whitefield",),
                          horizon_min=15),
        ]
        self.assertTrue(_metric_facts_support(
            31, "forecast_speed", facts,
            "What is the forecast speed near Koramangala?", None,
            "The forecast speed near Koramangala is 31 km/h at +15 minutes."))
        self.assertFalse(_metric_facts_support(
            31, "forecast_speed", facts,
            "What is the forecast speed near Koramangala?", None,
            "The forecast speed near Whitefield is 31 km/h at +15 minutes."))

    def test_eta_metrics_keep_current_total_baseline_and_achieved_values_distinct(self):
        result = {
            "tool": "get_journey", "ok": True, "availability": "live",
            "data": {"journey": {
                "journey_id": JOURNEY_ID, "journey_state": "completed",
                "eta_min": 30, "total_eta_min": 34, "baseline_eta_min": 25,
                "remaining_eta_min": 10, "achieved_total_min": 33,
            }},
        }
        question = ("What were my journey's current ETA, total ETA, baseline ETA, remaining ETA "
                    "and achieved duration?")
        self.assertFalse(_has_unsupported_claim(
            "The current ETA was 30 minutes; total ETA 34 minutes; baseline ETA 25 minutes; "
            "remaining ETA 10 minutes; achieved duration 33 minutes.",
            [result], question=question, selected_journey_id=JOURNEY_ID))
        self.assertTrue(_has_unsupported_claim(
            "The current ETA was 25 minutes.", [result],
            question="What is my current journey ETA?", selected_journey_id=JOURNEY_ID))
        self.assertTrue(_has_unsupported_claim(
            "The achieved journey duration was 30 minutes.", [result],
            question="What was my achieved journey duration?",
            selected_journey_id=JOURNEY_ID))


class TestAlternativeRouteFallback(GroundingTestCase):
    """Stage 4: an unsupported alternative-route claim falls back to a grounded line that keeps
    "no alternative was found" apart from "the alternative data could not be checked"."""

    def _write_decision(self, action="hold", alternative=None, find_ok=True,
                        find_skipped=False, find_summary="3 searched, 0 usable"):
        state = _journey_state()
        decision = state["decisions"][JOURNEY_ID][0]
        decision["action"] = action
        decision["alternative"] = alternative
        decision["tool_calls"] = [
            {"tool": "score_current_route", "ok": True, "summary": "17.2 min left"},
            {"tool": "check_incidents_on_route", "ok": True,
             "summary": "0 reported and 0 watched on the road ahead"},
            {"tool": "find_alternatives", "ok": find_ok,
             "skipped": True if find_skipped else None, "summary": find_summary},
        ]
        self.write("journey_state.json", state)
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})
        return state

    def test_no_alternative_found_is_distinct_from_cannot_confirm(self):
        self.write_journeys()
        recommendations = get_route_recommendations(self.sources)

        text = _alternative_route_fallback([recommendations])

        self.assertIn("not recommending an alternative route", text)
        self.assertNotIn("can't confirm", text.lower())

    def test_failed_alternative_search_reports_cannot_confirm(self):
        self._write_decision(find_ok=False, find_summary="the road graph could not be searched")
        recommendations = get_route_recommendations(self.sources)

        text = _alternative_route_fallback([recommendations])

        self.assertIn("could not evaluate alternative routes", text)
        self.assertIn("can't confirm", text.lower())

    def test_missing_snapshot_reports_data_not_published(self):
        journeys = get_journeys(self.sources)
        self.assertEqual(journeys["availability"], "missing")

        text = _alternative_route_fallback([journeys])

        self.assertIn("not been published", text)

    def test_empty_snapshot_reports_no_journey_to_compare_against(self):
        self.write("journey_state.json",
                   {"updated_at": iso(utc_now()), "journeys": {}, "decisions": {}})
        self.write("journey_switches.json", {"switch_count": 0, "switches": []})
        recommendations = get_route_recommendations(self.sources)
        self.assertEqual(recommendations["availability"], "empty")

        text = _alternative_route_fallback([recommendations])

        self.assertIn("not watching a journey", text)

    def test_live_recommendation_is_stated_with_its_gain(self):
        self._write_decision(action="recommend_switch", alternative={
            "rank": 1, "eta_min": 22.0, "remaining_eta_min": 13.5, "gain_min": 3.7,
            "gain_pct": 21.6, "total_length_km": 15.1, "turn_off_after_km": 2.0})
        recommendations = get_route_recommendations(self.sources)

        text = _alternative_route_fallback([recommendations])

        self.assertIn("A faster route is recommended", text)
        self.assertIn("3.7", text)

    def test_turn_answer_replaces_an_unsupported_alternative_claim(self):
        self.write_journeys()
        provider = FixedProvider("There is a faster route that saves 12 minutes.")

        reply = self.agent(provider).answer("Is there a faster route for my journey?")

        self.assertNotIn("12 minutes", reply.text)
        self.assertIn("not recommending an alternative route", reply.text)

    def test_alternative_check_helper_reads_only_the_structured_trace(self):
        self.assertFalse(_alternative_check_failed({"evaluation": [
            {"tool": "find_alternatives", "ok": True, "summary": "3 searched, 0 usable"}]}))
        self.assertFalse(_alternative_check_failed({"evaluation": [
            {"tool": "find_alternatives", "ok": True, "skipped": True,
             "summary": "too close to the destination to be worth rerouting"}]}))
        self.assertTrue(_alternative_check_failed({"evaluation": [
            {"tool": "find_alternatives", "ok": False,
             "summary": "the road graph could not be searched"}]}))
        self.assertFalse(_alternative_check_failed({}))

    def test_structured_alternative_state_distinguishes_outcomes(self):
        self.write_journeys()
        journey = get_journey(self.sources, JOURNEY_ID)["data"]["journey"]
        self.assertEqual(journey["alternative_state"], "not_checked")

        self._write_decision(find_ok=True, find_summary="3 searched, 0 usable")
        journey = get_journey(self.sources, JOURNEY_ID)["data"]["journey"]
        self.assertEqual(journey["alternative_state"], "none")

        self._write_decision(find_ok=False, find_summary="could not search the graph")
        journey = get_journey(self.sources, JOURNEY_ID)["data"]["journey"]
        self.assertEqual(journey["alternative_state"], "unavailable")

        self._write_decision(action="recommend_switch",
                             alternative={"rank": 1, "gain_min": 3.7})
        journey = get_journey(self.sources, JOURNEY_ID)["data"]["journey"]
        self.assertEqual(journey["alternative_state"], "recommended")

        recommendations = get_route_recommendations(self.sources)
        self.assertEqual(recommendations["data"]["decisions"][0]["alternative_state"],
                         "recommended")


if __name__ == "__main__":
    unittest.main(verbosity=2)
