"""The User Interaction Agent: turn a traveller's question into a grounded answer.

One turn is a small tool-calling loop, the same shape an Amazon Bedrock agent would use:

    user question
      -> provider.converse(messages, tool specs, system prompt)
      -> either a final answer, or one or more tool calls
      -> run each tool through the registry (they are read-only and never raise)
      -> feed the results back to the provider
      -> provider returns the answer, grounded in those results

The loop is bounded by :data:`MAX_STEPS` so a misbehaving provider cannot spin forever. Nothing is
invented at any point: a tool reports what the other two agents published, or reports that the data
is missing, empty, stale or unavailable, and the agent repeats exactly that. When the provider
itself cannot be reached, the agent says so instead of answering from nothing.

Conversation memory (optional, Phase 2)
---------------------------------------
``answer(message, session_id=...)`` makes the turn part of a conversation: earlier user/assistant
text is loaded and sent to the provider as context, and the new question and answer are stored.
Only text is stored -- never tool results -- so every turn runs its tools fresh and a turn can never
be answered from stale evidence. Follow-up questions like "what about the delay?" are resolved from
session context (the last topic, the journeys and places already discussed).

With no ``session_id`` the agent behaves exactly as it did before memory existed: a stateless,
single turn that touches no database. Memory failures degrade to that same stateless behaviour.
There is still no proactive notification -- that is a later phase.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from webapp.interaction_agent.config import InteractionConfig
from webapp.interaction_agent.llm import (BedrockConverseProvider, INTENT_TOOL, JOURNEY_ID_RE,
                                          ProviderUnavailable, TOOL_INTENT, ToolCall, build_llm_provider,
                                          detect_followup, detect_intent,
                                          is_contextual_followup, location_argument,
                                          route_arguments)
from webapp.interaction_agent.memory import ConversationMemory
from webapp.interaction_agent.prompts import build_system_prompt
from webapp.interaction_agent.tools import build_default_registry

LOG = logging.getLogger(__name__)

# Every turn emits exactly one structured diagnostic line under this prefix, so a failure can be
# reconstructed from the logs without the message, the answer or any credential being recorded.
DIAGNOSTIC_PREFIX = "interaction_turn"

# A grounded turn needs at most: understand -> call one or more tools -> answer. A multi-part
# question can need several rounds (for example resolve places, plan a route, then check the
# forecast and route incidents), so the ceiling is six -- still small enough that a broken
# provider cannot loop forever.
MAX_STEPS = 6

# A corrective retry is bounded separately. Any tool-call round it requests still consumes the
# normal MAX_STEPS budget, so retrieval cannot create an unbounded retry loop.
GROUNDING_RETRY_LIMIT = 1

EMPTY_QUESTION_REPLY = "Please ask me something about traffic, your journey or the prediction system."

PROVIDER_ERROR_REPLY = ("I can't reach the language model right now, so I can't answer that. "
                        "The underlying traffic data is unaffected.")

NO_ANSWER_REPLY = ("I couldn't work out an answer to that from the available data. If you name the "
                   "area, journey or route you mean, I can look it up.")

_QUESTION_LIMITATION_FALLBACK = (
    "I couldn't verify a reliable answer to your current question from the available data.")

STEP_LIMIT_REPLY = ("I couldn't finish looking that up. Please try rephrasing the question.")
_GROUNDING_RETRY_LIMIT_CHARS = 12000
_PROMPT_LIST_LIMIT = 10
_PROMPT_STRING_LIMIT = 2400
_CONTEXT_REFERENCE_RE = re.compile(
    r"\b(?:there|it|that|those|these|them|they|same|again|more|either|both)\b|"
    r"^\s*(?:what|how)\s+about\b|^\s*anything\s+else\b|^\s*(?:and|also)\b",
    re.IGNORECASE)
_GROUNDING_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "get", "give", "has", "have", "how", "i", "in", "is",
    "it", "me", "my", "now", "of", "on", "or", "please", "right", "should", "the", "to",
    "up", "was", "were", "what", "when", "where", "which", "who", "why", "with", "would",
    "you", "your",
})

# Nova Lite sometimes emits a private reasoning block before the answer, and sometimes wraps the
# answer in a <response> block. A reasoning block is dropped WITH its contents (it is the model's
# scratchpad); an answer-wrapper or stray control tag is removed but its CONTENTS are kept, because
# the answer lives inside them.
_REASONING_BLOCK_RE = re.compile(
    r"<(?P<tag>thinking|reasoning|scratchpad|analysis)\b[^>]*>.*?(?:</(?P=tag)\s*>|$)",
    re.IGNORECASE | re.DOTALL)
_CONTROL_TAG_RE = re.compile(
    r"</?(?:thinking|reasoning|scratchpad|analysis|response|answer|final|channel)\b[^>]*>",
    re.IGNORECASE)
# The generic, content-free fallback lines. When more than one result could answer, a specific line
# is preferred so the traveller does not lose a real answer to a generic notice.
_GENERIC_FALLBACK_LINES = frozenset({
    "I couldn't retrieve that information right now.",
    "That source is stale, so I can't confirm current conditions.",
    "The latest journey decision is stale, so I can't confirm current journey details.",
    "That data has not been published yet.",
    "That journey isn't present in the current snapshot.",
    NO_ANSWER_REPLY,
})
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?%?(?![\w.])")
_NUMBER_WORDS = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0, "fifteen": 15.0,
    "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0,
}
_ALTERNATIVE_CLAIM_RE = re.compile(
    r"\b(?:alternative route|alternate route|another route|different route|faster route|"
    r"shorter route|route recommendation|route change|recommend(?:ed|ation)?\s+(?:an?\s+)?"
    r"route|rerout(?:e|ing)|detour|switch(?:ed)?\s+to|save(?:s|d)?\s+\d+)\b",
    re.IGNORECASE)
_FASTEST_CLAIM_RE = re.compile(
    r"\b(?:route|way|option)\b.{0,50}\b(?:fastest|quickest|shortest|best|optimal)\b|"
    r"\b(?:fastest|quickest|shortest|best|optimal)\s+(?:route|way|option)\b",
    re.IGNORECASE)
_ROUTE_INCIDENT_CLAIM_RE = re.compile(
    r"\b(?:incidents?|accidents?|jams?|closures?|hazards?|"
    r"congestion(?:\s+event(?:s|\(s\))?)?|"
    r"traffic\s+conditions?)\b.{0,90}\b(?:ahead|in\s+front|on\s+(?:the\s+)?"
    r"(?:road|route|way)|affecting\s+(?:your\s+)?(?:route|journey)|"
    r"along\s+(?:your\s+)?(?:route|way))\b|"
    r"\b(?:ahead|in\s+front|on\s+(?:the\s+)?(?:road|route|way)|"
    r"affecting\s+(?:your\s+)?(?:route|journey)|along\s+(?:your\s+)?"
    r"(?:route|way))\b.{0,90}\b(?:incidents?|accidents?|jams?|closures?|"
    r"hazards?|congestion(?:\s+event(?:s|\(s\))?)?|traffic\s+conditions?)\b",
    re.IGNORECASE)
_CITY_INCIDENT_CLAIM_RE = re.compile(
    r"\b(?:there\s+(?:are|is)|i\s+(?:see|found|can\s+confirm)|"
    r"(?:no|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
    r"(?:reported|open|active|current|resolved))\b.{0,70}\b"
    r"(?:incidents?|accidents?|jams?|closures?|hazards?|"
    r"congestion\s+event(?:s|\(s\))?)\b|"
    r"\b(?:incidents?|accidents?|jams?|closures?|hazards?|"
    r"congestion\s+event(?:s|\(s\))?)\b.{0,55}"
    r"\b(?:are|is|remain|reported|located|open|active|resolved)\b",
    re.IGNORECASE)
_CITYWIDE_SCOPE_RE = re.compile(
    r"\b(?:city[- ]?wide|across\s+(?:the\s+)?city|throughout\s+(?:the\s+)?city|"
    r"across\s+the\s+whole\s+city|city(?:'s)?\s+wide)\b",
    re.IGNORECASE)
_SYSTEM_STATUS_CLAIM_RE = re.compile(
    r"\b(?:prediction system|system|model service|forecast service|the model|the service)\b"
    r".{0,70}\b(?:running|up|ready|healthy|reachable|available|down|unavailable)\b|"
    r"\b(?:running|up|ready|healthy|reachable|available|down|unavailable)\b.{0,70}"
    r"\b(?:prediction system|system|model service|forecast service|the model|the service)\b",
    re.IGNORECASE)
_ROUTE_NAME_RE = re.compile(
    r"\b(?:via|through|along|take|use)\s+(?:the\s+)?"
    r"([a-z][a-z0-9'-]*(?:\s+[a-z0-9'-]+){0,4}\s+"
    r"(?:road|street|highway|flyover|bypass|expressway|junction))\b",
    re.IGNORECASE)
# On-demand route/place tools whose results are live evidence too. Listed explicitly (rather than
# derived) so adding an intent keyword can never silently widen the grounding source set.
_ROUTE_SOURCE_TOOLS = (
    "resolve_location", "plan_route", "get_location_traffic", "get_traffic_forecast",
    "get_areas_to_avoid", "suggest_departure", "start_journey_monitoring",
)
_SOURCE_TOOLS = set(INTENT_TOOL.values()) | {"get_journey"} | set(_ROUTE_SOURCE_TOOLS)

# Each numeric fact a tool reports belongs to a unit and a scope, and the metric name IS that
# unit+scope pair: ``remaining_eta`` is journey minutes still to run, ``observed_speed`` is a TomTom
# measurement while ``forecast_speed`` is a DCRNN prediction, ``route_incident_count`` counts events
# on the traveller's route while ``city_incident_count`` counts them city-wide. Keeping the unit and
# scope with the value is what lets grounding tell "about 26 minutes" from "about 26 km/h" and a
# route count from a city-wide one.
_METRIC_UNIT = {
    "delay": "min", "eta": "min", "total_eta": "min", "baseline_eta": "min",
    "achieved_duration": "min", "remaining_eta": "min", "saving": "min",
    "horizon": "min", "distance": "km", "speed": "km/h", "observed_speed": "km/h",
    "forecast_speed": "km/h", "free_flow_speed": "km/h", "progress": "pct",
    "journey_count": "count", "switch_count": "count", "city_incident_count": "count",
    "active_incident_count": "count", "severe_incident_count": "count",
    "moderate_incident_count": "count", "route_incident_count": "count",
    "route_severe_incident_count": "count", "route_moderate_incident_count": "count",
    "location_incident_count": "count", "location_severe_incident_count": "count",
    "location_moderate_incident_count": "count", "area_incident_count": "count",
    "area_severe_incident_count": "count", "area_moderate_incident_count": "count",
    "junction_incident_count": "count", "junction_severe_incident_count": "count",
    "junction_moderate_incident_count": "count",
    "area_count": "count", "junction_count": "count",
}
_METRIC_SCOPE = {
    "delay": "journey", "eta": "journey", "total_eta": "journey",
    "baseline_eta": "journey", "achieved_duration": "journey",
    "remaining_eta": "journey", "saving": "route",
    "horizon": "forecast", "distance": "route", "speed": "place", "observed_speed": "observed",
    "forecast_speed": "forecast", "free_flow_speed": "free_flow", "progress": "coverage",
    "journey_count": "city", "switch_count": "journey", "city_incident_count": "city",
    "active_incident_count": "city", "severe_incident_count": "city_severe",
    "moderate_incident_count": "city_moderate", "route_incident_count": "route",
    "route_severe_incident_count": "route_severe",
    "route_moderate_incident_count": "route_moderate",
    "location_incident_count": "location",
    "location_severe_incident_count": "location_severe",
    "location_moderate_incident_count": "location_moderate",
    "area_incident_count": "area", "area_severe_incident_count": "area_severe",
    "area_moderate_incident_count": "area_moderate",
    "junction_incident_count": "junction",
    "junction_severe_incident_count": "junction_severe",
    "junction_moderate_incident_count": "junction_moderate",
    "area_count": "area", "junction_count": "junction",
}
_LOCAL_INCIDENT_METRICS = frozenset({
    "location_incident_count", "location_severe_incident_count",
    "location_moderate_incident_count", "area_incident_count",
    "area_severe_incident_count", "area_moderate_incident_count",
    "junction_incident_count", "junction_severe_incident_count",
    "junction_moderate_incident_count",
})
# A content-free, meta reply to a real question -- an offer of help or a bare acknowledgement rather
# than an answer. Detecting these is the relevance half of grounding: a reply can be factually
# blameless (it claims nothing) and still fail to address what was asked.
_NON_ANSWER_RE = re.compile(
    r"^\s*(?:sure|okay|ok|hello|hi|hey|greetings|thanks|thank\s+you)\b[\s!.,]*$|"
    r"\b(?:how\s+can\s+i\s+help|how\s+may\s+i\s+help|i(?:'m| am)\s+here\s+to\s+help|"
    r"i\s+can\s+help\s+you\s+with|what\s+would\s+you\s+like(?:\s+to\s+(?:know|ask))?|"
    r"feel\s+free\s+to\s+ask|let\s+me\s+know\s+(?:if|what|how)|"
    r"is\s+there\s+anything\s+else|happy\s+to\s+help)\b",
    re.IGNORECASE)
# A limitation statement ("I can't confirm the ETA right now") is a legitimate, relevant answer to a
# live question even though it names no subject, so it is never treated as off-topic.
_HEDGE_RE = re.compile(
    r"\b(?:can(?:'|no)?t|cannot|unable|don(?:'|no)?t\s+have|do\s+not\s+have|"
    r"no\s+(?:verified|available|current|data|confirmed)|"
    r"not\s+(?:available|verified|sure|able|known|confirmed)|would\s+need|"
    r"may\s+be\s+out\s+of\s+date|not\s+published|isn(?:'|o)?t\s+available)\b",
    re.IGNORECASE)
# An answer that is ABOUT journeys rather than about the route that was asked for: "you have no
# active journeys", "your journey is being watched". Factually fine, but off-topic when the
# traveller asked for the travel time between two places.
_JOURNEY_SCOPE_ANSWER_RE = re.compile(
    r"\b(?:no|none|any|there\s+(?:are|is)|you\s+(?:have|are\s+watching))\b[^.!?]{0,32}\bjourneys?\b|"
    r"\bjourneys?\b[^.!?]{0,32}\b(?:active|being\s+(?:watch|monitor|track)|watched|completed)\b",
    re.IGNORECASE)


@dataclass(frozen=True)
class GroundingFact:
    """One numeric fact a tool reported, with the unit and scope the number belongs to.

    ``fresh`` records whether the snapshot the fact came from was current, so a stale figure can be
    told from a live one without re-reading the source.
    """

    metric: str
    value: float
    unit: str
    scope: str
    source: str = ""
    fresh: bool = True
    journey_id: Optional[str] = None
    entity: Optional[str] = None
    entity_aliases: Tuple[str, ...] = ()
    route_key: Optional[str] = None
    route_rank: Optional[int] = None
    horizon_min: Optional[float] = None


def _numbers_match(value, supported):
    """True when ``value`` is the same figure as ``supported`` up to a rounding paraphrase.

    A traveller-facing answer legitimately rounds -- "25.7 minutes" said as "about 26 minutes", or a
    percentage given to the nearest whole number. Treating such a rounding as an unsupported value
    was the largest source of false rejects in the audit, so a whole-unit (0.5) plus a small
    relative tolerance is allowed; a materially different number is still rejected.
    """
    if abs(value - supported) < 0.000001:
        return True
    tolerance = max(0.5, abs(supported) * 0.01)
    return abs(value - supported) <= tolerance + 1e-9


def _looks_like_a_question(text):
    """True when the message is a real ask, not a greeting or a one-word aside."""
    if _NON_ANSWER_RE.search(text or ""):
        return False
    return len(re.findall(r"[a-z0-9']+", (text or "").lower())) >= 3


def _is_generic_non_answer(text, results, question):
    """True when the reply is a meta/greeting non-answer to a real live-data question.

    Relevance, not accuracy: the reply may claim nothing false yet still dodge the question. It is
    only flagged when the turn actually fetched live evidence, the traveller asked a real question,
    the reply offers generic help rather than an answer, and it neither makes a live claim nor
    states a data limitation (which is itself a relevant, honest reply).
    """
    if not results or not _looks_like_a_question(question):
        return False
    if not _NON_ANSWER_RE.search(text or "") or _HEDGE_RE.search(text or ""):
        return False
    return not _contains_specific_live_claim(text)


def strip_thinking_tags(text: str) -> str:
    """Remove Nova reasoning blocks and answer-wrapper / control tags.

    Reasoning blocks (``<thinking>`` and similar, closed or not) are dropped together with their
    contents. Answer-wrapper and stray control tags (``<response>`` and similar) are removed but
    their contents are KEPT, because the answer is inside them.
    """
    cleaned = _REASONING_BLOCK_RE.sub("", str(text or ""))
    cleaned = _CONTROL_TAG_RE.sub("", cleaned)
    return cleaned.strip()


# A tool result carries some fields only as internal bookkeeping: the raw junction-id list a route
# passes, its raw geometry, and the resolved endpoint coordinates. A natural-language answer never
# cites an id list or a latitude, and grounding is validated against the untrimmed result anyway,
# so the copy handed to the model drops them. Every human-readable figure -- ETAs, distances,
# counts, incidents, rationale -- is kept, so no answer the traveller can receive loses evidence.
_PROMPT_DROP_KEYS = frozenset({
    "junction_ids", "geometry", "spine", "segments",
    "origin_coordinates", "destination_coordinates",
})
_PROMPT_DROP_WHEN_NUMBER = frozenset({"lat", "lon"})


def _compact_for_prompt(value, list_limit=_PROMPT_LIST_LIMIT):
    """Return a bounded provider copy; the complete result remains available to grounding."""
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key in _PROMPT_DROP_KEYS:
                continue
            if key in _PROMPT_DROP_WHEN_NUMBER and isinstance(item, (int, float)) \
                    and not isinstance(item, bool):
                continue
            if isinstance(item, list) and len(item) > list_limit:
                compact[key] = [_compact_for_prompt(entry, list_limit)
                                for entry in item[:list_limit]]
                compact[key + "_omitted_count"] = len(item) - list_limit
            else:
                compact[key] = _compact_for_prompt(item, list_limit)
        return compact
    if isinstance(value, list):
        return [_compact_for_prompt(item, list_limit) for item in value[:list_limit]]
    if isinstance(value, str) and len(value) > _PROMPT_STRING_LIMIT:
        return value[:_PROMPT_STRING_LIMIT] + " [truncated]"
    return value


def _normalised_phrase(value):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold())).strip()


def _context_mentions_question(question, context):
    text = _normalised_phrase(question)
    if not text:
        return False
    for key in ("places", "journey_ids"):
        for value in (context or {}).get(key) or []:
            phrase = _normalised_phrase(value)
            if phrase and re.search(r"(?:^|\s)%s(?:\s|$)" % re.escape(phrase), text):
                return True
    selected = _normalised_phrase(_selected_journey_id(context))
    return bool(selected and re.search(r"(?:^|\s)%s(?:\s|$)" % re.escape(selected), text))


def _has_context_reference(question, context):
    if not context:
        return False
    if _context_mentions_question(question, context):
        return True
    lowered = str(question or "").lower()
    if re.search(r"\bare\s+there\b", lowered):
        lowered = re.sub(r"\bare\s+there\b", " ", lowered)
    return bool(_CONTEXT_REFERENCE_RE.search(lowered))


def _intent_for_turn(question, context=None):
    """Resolve a short follow-up against its prior subject without carrying stale entities."""
    intent = detect_intent(question)
    if (intent == "journey" and context and context.get("last_intent")
            and context.get("last_intent") != "journey"
            and _has_context_reference(question, context)
            and not _journey_scoped_question(question, context)):
        return context.get("last_intent")
    return intent


def _history_for_question(history, question, context):
    """Replay recent turns only when the current message actually refers to them."""
    if not history:
        return []
    if route_arguments(question) or location_argument(question):
        return []
    if _has_context_reference(question, context):
        return history
    pending_route = (context or {}).get("pending_route")
    if (isinstance(pending_route, dict) and not detect_intent(question)
            and not route_arguments(question) and _endpoint_answer(question)):
        return history
    return []


def _selected_journey_id(context):
    """The journey the traveller has selected on the dashboard this turn, if any."""
    value = (context or {}).get("selected_journey_id")
    return str(value) if value else None


def _explicit_route_or_journey(question):
    """True when the message names its own origin/destination or journey id.

    An explicit route or journey in the message always takes priority over the dashboard-selected
    journey, so the selection is not injected as evidence when the traveller has named their own.
    """
    return bool(route_arguments(question) or JOURNEY_ID_RE.search(question or ""))


def _required_tool_call(question, context):
    """Resolve the live source to read before the model can answer a live-data question."""
    route = route_arguments(question)
    if route:
        origin, destination = route
        return "plan_route", {"origin": origin, "destination": destination}
    match = JOURNEY_ID_RE.search(question or "")
    if match:
        return "get_journey", {"journey_id": match.group(1)}
    place = location_argument(question)
    if place and detect_intent(question) == "congestion":
        return "get_location_traffic", {"place": place}
    selected = _selected_journey_id(context)
    followup_intent = detect_followup(question, context)
    direct_intent = detect_intent(question)
    if direct_intent is None and _FUTURE_OR_PAST_REFERENCE_RE.search(question or ""):
        return None
    if direct_intent and direct_intent != "journey":
        return INTENT_TOOL[direct_intent], {}
    if direct_intent == "journey" and not is_contextual_followup(question):
        # The dashboard selection defines which journey "my journey" means this turn.
        if selected:
            return "get_journey", {"journey_id": selected}
        return "get_journeys", {}

    intent = followup_intent or direct_intent
    journey_ids = (context or {}).get("journey_ids") or []
    mentions_journey = bool(re.search(r"\b(?:journey|trip|route)\b", question,
                                      re.IGNORECASE))
    if intent == "journey":
        if selected:
            return "get_journey", {"journey_id": selected}
        if len(journey_ids) == 1:
            return "get_journey", {"journey_id": journey_ids[0]}
        if journey_ids or mentions_journey:
            return "get_journeys", {}
        return None
    tool = INTENT_TOOL.get(intent)
    return (tool, {}) if tool else None


def _required_tool_calls(question, context):
    """Fetch only complementary evidence needed to answer route-specific incident questions."""
    required = _required_tool_call(question, context)
    if not required:
        return []
    calls = [required]
    if required[0] == "get_incidents" and _route_specific_incident_question(question):
        selected = _selected_journey_id(context)
        calls.append(("get_journey", {"journey_id": selected}) if selected
                     else ("get_journeys", {}))
    return calls


_ROUTE_SPECIFIC_INCIDENT_RE = re.compile(
    r"\b(?:a+h+ead|in\s+front|on\s+(?:my|the)\s+(?:route|journey|way)|"
    r"along\s+(?:my|the)\s+(?:route|journey|way)|"
    r"(?:my|the)\s+(?:route|journey)|in\s+front\s+of\s+me)\b",
    re.IGNORECASE)


def _route_specific_incident_question(question):
    return bool(_ROUTE_SPECIFIC_INCIDENT_RE.search(question or ""))


def _selected_journey_seed(question, context):
    """Refresh the selected journey only for a monitored-journey question or follow-up."""
    selected = _selected_journey_id(context)
    if not selected or route_arguments(question) or location_argument(question):
        return None
    if _journey_scoped_question(question, context):
        return "get_journey", {"journey_id": selected}
    if detect_intent(question) is None and _FUTURE_OR_PAST_REFERENCE_RE.search(question or ""):
        return None
    if (detect_followup(question, context) == "journey"
            and _journey_scoped_question(question, context)):
        return "get_journey", {"journey_id": selected}
    if (detect_intent(question) is None and _has_context_reference(question, context)
            and context.get("last_intent") == "journey"):
        return "get_journey", {"journey_id": selected}
    return None


_FUTURE_OR_PAST_REFERENCE_RE = re.compile(
    r"\b(?:tomorrow|yesterday|tonight|next\s+(?:day|week|month)|later)\b",
    re.IGNORECASE)


def _provider_context(question, context):
    """Expose only memory that the current turn can reasonably be referring to."""
    if not context:
        return None
    result = {}
    intent = _intent_for_turn(question, context)
    referenced = _has_context_reference(question, context)
    explicit_route = bool(route_arguments(question))
    explicit_place = location_argument(question)
    pending_route = (context.get("pending_route")
                     if isinstance(context.get("pending_route"), dict) else None)
    route_clarification = bool(
        pending_route and not intent and not explicit_route and _endpoint_answer(question))
    explicit_journey = bool(_journey_scoped_question(question, context))

    if explicit_route:
        pass
    elif explicit_journey:
        if context.get("last_intent") == "journey" or _selected_journey_id(context):
            result["last_intent"] = "journey"
        if context.get("journey_ids"):
            result["journey_ids"] = context["journey_ids"]
        if _selected_journey_id(context):
            result["selected_journey_id"] = _selected_journey_id(context)
    elif route_clarification:
        result["pending_route"] = pending_route
        if context.get("places"):
            result["places"] = context["places"]
    elif referenced:
        if context.get("last_intent"):
            result["last_intent"] = context["last_intent"]
        if context.get("places"):
            if explicit_place:
                result["places"] = [explicit_place]
            else:
                result["places"] = context["places"]
        if (context.get("last_intent") == "journey"
                and context.get("journey_ids") and not explicit_place):
            result["journey_ids"] = context["journey_ids"]
            if _selected_journey_id(context):
                result["selected_journey_id"] = _selected_journey_id(context)
    elif explicit_place:
        result["places"] = [explicit_place]

    if (referenced or explicit_journey or route_clarification) \
            and context.get("last_answer_grounded") is False:
        result["last_answer_grounded"] = False
    return result or None


def _journey_still_carried(journey_id, results):
    """Whether a selected journey id is still worth keeping in session context.

    A journey the traveller selected stays selected across follow-ups, but once the fresh evidence
    shows it has completed, expired or no longer exists, carrying it forward would let a later turn
    treat a finished journey as a live one. Only results that actually looked the journey up are
    considered; a turn that never checked it leaves the selection untouched.
    """
    for result in results or []:
        data = result.get("data") or {}
        journey = data.get("journey")
        if isinstance(journey, dict) and journey.get("journey_id") == journey_id:
            return journey.get("journey_state") not in ("completed", "expired")
        if (result.get("tool") == "get_journey"
                and data.get("requested_journey_id") == journey_id
                and result.get("availability") == "missing"):
            return False
        for item in data.get("journeys") or []:
            if isinstance(item, dict) and item.get("journey_id") == journey_id:
                return item.get("journey_state") not in ("completed", "expired")
    return True


def _selection_to_carry(requested_selection, results):
    """The selected journey id to persist for next turn, or None to forget it.

    A journey that has finished, expired or vanished is dropped so a follow-up cannot mistake it for
    an active one; a journey the turn never looked up is kept unchanged.
    """
    if not requested_selection:
        return None
    return requested_selection if _journey_still_carried(requested_selection, results) else None


# -- pending route enquiries -------------------------------------------------
# A route enquiry can name a place the gazetteer does not know ("BMS College"), so the planner asks
# for a landmark and the traveller answers with one ("Banashankari"). The enquiry is kept in session
# context -- origin, destination and which endpoint is still unresolved -- so the answer CONTINUES
# the original route instead of being mistaken for a new topic, and so the dashboard's selected
# journey is never substituted for the route the traveller actually asked about.

_ENDPOINT_LEAD_RE = re.compile(
    r"^\s*(?:it'?s|its|near|at|in|around|use|try|the|maybe|about|perhaps|probably|"
    r"i\s+mean|that'?s|thats|i\s+think|call\s+it|make\s+it)\s+", re.IGNORECASE)


def _endpoint_answer(text):
    """The place reference a clarification reply supplies, or None when it is not one.

    A clarification answer is short and carries no topic keyword of its own; longer text, or text
    with a topic, is a new question rather than the missing endpoint.
    """
    value = str(text or "").strip()
    if not value:
        return None
    value = _ENDPOINT_LEAD_RE.sub("", value).strip()
    words = [word for word in re.split(r"\s+", value.strip(" .,!?")) if word]
    if not words or len(words) > 6:
        return None
    return " ".join(words).strip(" .,!?")


def _clarification_call(question, context, registry):
    """The ``plan_route`` call that continues a pending route enquiry, or ``None``.

    Used only when the previous turn left a route enquiry unresolved AND the current message reads
    as the missing endpoint: it resolves to a known place and is not itself a new route or a new
    topic. The resolved place replaces the unresolved endpoint; the other endpoint is reused as-is,
    so no coordinate or estimate is ever invented.
    """
    pending = (context or {}).get("pending_route")
    if not isinstance(pending, dict):
        return None
    origin = str(pending.get("origin") or "").strip()
    destination = str(pending.get("destination") or "").strip()
    unresolved = pending.get("unresolved")
    if not origin or not destination or unresolved not in ("origin", "destination"):
        return None
    if route_arguments(question) or detect_intent(question):
        return None
    answer = _endpoint_answer(question)
    if not answer:
        return None
    if registry is not None:
        resolved = registry.call("resolve_location", {"query": answer})
        if resolved.get("availability") != "live":
            return None
    if unresolved == "origin":
        origin = answer
    else:
        destination = answer
    return "plan_route", {"origin": origin, "destination": destination}


def _pending_route_update(question, invocations, results):
    """How the pending route enquiry changes after a turn.

    Returns ``("set", dict)`` to remember an unresolved enquiry, ``("clear", None)`` to forget a
    resolved one (or one the traveller moved on from), or ``("keep", None)`` to leave it unchanged.
    """
    plan_invocations = [inv for inv in invocations if inv.name == "plan_route"]
    plans = [result for result in results if result.get("tool") == "plan_route"]
    if not plans:
        # A fresh topic means the traveller moved on; anything else leaves the enquiry pending.
        if detect_intent(question) and not route_arguments(question):
            return "clear", None
        return "keep", None
    last = plans[-1]
    if not last.get("ok", True):
        return "keep", None
    data = last.get("data") or {}
    if not data.get("unresolved"):
        return "clear", None                       # the route resolved (traffic-aware or free-flow)
    unresolved = data.get("unresolved")
    if unresolved not in ("origin", "destination"):
        return "keep", None
    arguments = plan_invocations[-1].arguments if plan_invocations else {}
    origin = str(arguments.get("origin") or "").strip()
    destination = str(arguments.get("destination") or "").strip()
    if not origin or not destination:
        return "keep", None
    return "set", {"origin": origin, "destination": destination, "unresolved": unresolved}


def _tool_fallback(results, preferred_tools=None, question=None, context=None):
    """Return one concise fallback drawn from the tool that best fits this question.

    It speaks with a single voice: it uses the result of the tool the question was about and returns
    just that one line. It never concatenates several unrelated tool summaries and never repeats the
    same line. When the fitting tool only has a generic notice but another selected tool has a
    specific answer, the specific answer is used instead.
    """
    preferred_tools = list(dict.fromkeys(preferred_tools or []))
    ordered = []
    for name in preferred_tools:
        result = next((item for item in reversed(results) if item.get("tool") == name), None)
        if result is not None:
            ordered.append(result)
    if not ordered and results and not preferred_tools:
        ordered = [results[-1]]

    generic = None
    seen = set()
    for result in ordered:
        line = _tool_result_fallback(result)
        if not line:
            continue
        key = " ".join(line.split()).lower()
        if key in seen:
            continue
        seen.add(key)
        if line in _GENERIC_FALLBACK_LINES:
            if generic is None:
                generic = line
            continue
        return line
    if generic and not question:
        return generic
    if location_argument(question):
        return "I couldn't retrieve current traffic evidence for that location."
    if route_arguments(question):
        return "I couldn't retrieve a current route estimate for that origin and destination."
    intent = _intent_for_turn(question or "", context)
    if intent == "system":
        return "I couldn't confirm the prediction system's current status."
    if intent == "journey":
        return "I couldn't retrieve current evidence for the monitored journey."
    return NO_ANSWER_REPLY


def _fallback_response_supported(text, question, results, context=None, allowed_tools=None):
    """Check that a deterministic fallback comes from a current, question-relevant tool result."""
    if text in (NO_ANSWER_REPLY, _QUESTION_LIMITATION_FALLBACK):
        return bool(str(question or "").strip())
    if (location_argument(question)
            and "traffic evidence for that location" in str(text).casefold()):
        return True
    if (route_arguments(question)
            and "route estimate for that origin and destination" in str(text).casefold()):
        return True
    allowed = set(allowed_tools or _fallback_tools_for_question(question, [], context))
    matching = [result for result in results or [] if result.get("tool") in allowed]
    if not matching:
        return False
    if (_ROUTE_INCIDENT_CLAIM_RE.search(text or "")
            and _route_specific_incident_question(question)
            and any(result.get("tool") in _JOURNEY_EVIDENCE_TOOLS for result in matching)
            and not _unsupported_route_incident_claim(text, results)):
        return True
    if (_ALTERNATIVE_CLAIM_RE.search(text or "")
            and _alternative_route_fallback(results) == text):
        return True
    for result in matching:
        if (result.get("tool") == "get_areas_to_avoid"
                and _areas_to_avoid_fallback(result) == text):
            return True
    if (_route_specific_incident_question(question)
            and "stale" in str(text).casefold()
            and "incident" in str(text).casefold()
            and any(result.get("tool") in _JOURNEY_EVIDENCE_TOOLS
                    and result.get("availability") == "stale" for result in matching)):
        return True
    for result in matching:
        headline = str(result.get("headline") or "")
        details = [str(item) for item in (result.get("details") or [])]
        if text == headline or text in details:
            return True
        if result.get("availability") not in ("live", "empty") or not result.get("ok", True):
            continue
        if ("multiple active journeys" in text.casefold()
                and result.get("tool") in _JOURNEY_EVIDENCE_TOOLS):
            data = result.get("data") or {}
            records = ([data["journey"]] if isinstance(data.get("journey"), dict) else
                       data.get("journeys") or data.get("decisions") or [])
            active = [item for item in records
                      if isinstance(item, dict) and item.get("journey_state") == "active"
                      and not item.get("stale")]
            if len(active) > 1:
                return True

        evidence, numbers, _, _, _, _, _, facts = _result_evidence([result])
        supported = True
        for match in _NUMBER_RE.finditer(text):
            try:
                value = float(match.group(0).rstrip("%"))
            except ValueError:
                supported = False
                break
            if not any(_numbers_match(value, number) for number in numbers):
                supported = False
                break
            metric = _numeric_metric(text, match.start(), match.end())
            sentence = _claim_sentence(text, match.start(), match.end())
            if metric and not _metric_facts_support(
                    value, metric, facts, question, _selected_journey_id(context),
                    sentence, context):
                supported = False
                break
            if not metric and not _untyped_facts_support(
                    value, facts, question, _selected_journey_id(context), sentence, context):
                supported = False
                break
        if not supported:
            continue
        if any(term in text.casefold() and term not in evidence for term in
               ("heavy", "moderate", "free-flow", "congested", "blocked", "incident")):
            continue
        if any(match.group(1).casefold() not in evidence
               for match in _ROUTE_NAME_RE.finditer(text)):
            continue
        return True
    return False


def _fallback_tools_for_question(question, preferred_tools, context=None):
    """Prefer evidence sources for the latest topic over tools called for other context."""
    route = route_arguments(question)
    if route:
        return ["plan_route"]
    if location_argument(question):
        return ["get_location_traffic"]
    if (_route_specific_incident_question(question)
            and ("get_incidents" in (preferred_tools or [])
                 or _intent_for_turn(question, context) == "incidents")):
        return ["get_journey", "get_journeys", "get_incidents"]
    intent = _intent_for_turn(question or "", context)
    if intent == "system":
        return ["get_system_status"]
    if intent == "journey":
        return ["get_journey", "get_journeys"]
    if intent == "incidents":
        return (["get_journey", "get_journeys", "get_incidents"]
                if _route_specific_incident_question(question)
                else ["get_incidents"])
    if intent == "congestion":
        return ["get_congestion_summary", "get_areas_to_avoid"]
    if intent == "alternatives":
        return ["get_route_recommendations"]
    return list(preferred_tools or [])


def _areas_to_avoid_fallback(result):
    availability = result.get("availability")
    headline = str(result.get("headline") or "").strip()
    if availability != "live":
        return headline or "I can't confirm current areas to avoid."
    data = result.get("data") or {}
    heavy_areas = [
        str(item.get("area")).strip()
        for item in data.get("heavy_areas") or []
        if isinstance(item, dict) and item.get("area")
    ]
    incident_lines = []
    for event in data.get("incidents") or []:
        if not isinstance(event, dict):
            continue
        severity = (event.get("severity_class")
                    or str(event.get("severity") or "").casefold())
        severity_label = {
            "high": "high-severity", "heavy": "high-severity",
            "moderate": "moderate-severity", "medium": "moderate-severity",
        }.get(severity)
        if not severity_label:
            continue
        area = str(event.get("area") or "").strip()
        junction_names = list(dict.fromkeys(
            str(item.get("name")).strip()
            for item in event.get("affected_junctions") or []
            if isinstance(item, dict) and item.get("name")))
        if not junction_names and event.get("anchor_name"):
            junction_names = [str(event["anchor_name"]).strip()]
        if junction_names:
            location = "junction(s) %s" % ", ".join(junction_names[:4])
            if area:
                location += " in area %s" % area
            incident_lines.append("%s incident at %s" % (severity_label, location))
        elif area:
            incident_lines.append("%s incident in area %s" % (severity_label, area))

    parts = []
    if heavy_areas:
        count = data.get("area_count")
        shown = ", ".join(heavy_areas[:5])
        extra = (count - min(len(heavy_areas), 5)
                 if isinstance(count, int) and count > min(len(heavy_areas), 5) else 0)
        if extra:
            shown += ", and %d more" % extra
        parts.append("Current heavy-congestion areas: %s." % shown)
    if incident_lines:
        parts.append("Reported incident locations: %s." % "; ".join(incident_lines[:4]))
    if parts:
        return " ".join(parts)
    return headline or "No named areas or junctions are available in the current result."


def _tool_result_fallback(result):
    if not result.get("ok", True):
        return "I couldn't retrieve that information right now."

    tool = result.get("tool")
    availability = result.get("availability")
    data = result.get("data") or {}
    if tool == "get_areas_to_avoid":
        return _areas_to_avoid_fallback(result)
    # On-demand route/place tools already phrase their own outcome -- a plan, a comparison, an
    # "I couldn't find that place", an unsupported-horizon note or an unavailability note -- so the
    # headline is returned as-is rather than being replaced by a generic source message.
    if tool in _ROUTE_SOURCE_TOOLS:
        headline = str(result.get("headline") or "").strip()
        details = result.get("details") or []
        if headline and details and tool in ("get_location_traffic", "get_traffic_forecast"):
            return headline + " " + str(details[0])
        return headline or NO_ANSWER_REPLY
    if availability == "stale":
        if tool in ("get_journey", "get_journeys", "get_route_recommendations"):
            return "The latest journey decision is stale, so I can't confirm current journey details."
        return "That source is stale, so I can't confirm current conditions."
    if availability == "missing":
        if (data.get("requested_journey_id")
                and data.get("snapshot_availability") not in ("missing", "unavailable")):
            return "That journey isn't present in the current snapshot."
        return "That data has not been published yet."
    if availability == "unavailable":
        return str(result.get("headline") or "That source is unavailable right now.")
    if tool == "get_incidents":
        return _incident_result_fallback(result)

    if tool in ("get_journey", "get_journeys", "get_route_recommendations"):
        if tool == "get_route_recommendations":
            journeys = data.get("decisions") or []
        elif isinstance(data.get("journey"), dict):
            journeys = [data["journey"]]
        else:
            journeys = data.get("journeys") or []

        current = [item for item in journeys
                   if isinstance(item, dict) and item.get("journey_state") == "active"
                   and not item.get("stale")]
        if len(current) > 1:
            return ("I found multiple active journeys, so I can't tell which one you mean. "
                    "Which journey are you asking about?")
        if len(current) == 1:
            rationale = current[0].get("rationale")
            if rationale and not _FASTEST_CLAIM_RE.search(str(rationale)):
                return str(rationale)
        active = [item for item in journeys
                  if isinstance(item, dict) and item.get("journey_state") == "active"]
        if active:
            if any(not item.get("stale") for item in active):
                details = result.get("details") or []
                if details:
                    return str(details[0])
                return str(result.get("headline") or "Your journey is being watched.")
            return "The latest journey decision is stale, so I can't confirm current journey details."
        completed = [item for item in journeys
                     if isinstance(item, dict) and item.get("journey_state") == "completed"]
        if completed:
            rationale = completed[0].get("rationale")
            if rationale and not _FASTEST_CLAIM_RE.search(str(rationale)):
                return str(rationale)
            details = result.get("details") or []
            if details:
                return str(details[0])
            return "That journey is completed; there is no current route recommendation."
        if availability == "empty":
            return str(result.get("headline") or "No journey is being watched right now.")

    headline = str(result.get("headline") or "").strip()
    if availability == "empty" or tool == "get_system_status" or not headline:
        return headline or NO_ANSWER_REPLY
    details = result.get("details") or []
    if tool in ("get_incidents", "get_congestion_summary") and details:
        return headline + " " + str(details[0])
    return headline


def _incident_result_fallback(result):
    data = result.get("data") or {}
    events_value = data.get("events")
    events = events_value if isinstance(events_value, list) else []
    count = data.get("event_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        if not isinstance(events_value, list):
            headline = str(result.get("headline") or "").strip()
            details = result.get("details") or []
            if headline and details:
                return headline + " " + str(details[0])
            return headline or NO_ANSWER_REPLY
        count = len(events)
    if count == 0:
        line = "No congestion events are currently reported in the citywide feed."
    elif count is not None:
        noun = "event" if count == 1 else "events"
        line = ("There %s %d congestion %s reported in the citywide feed."
                % ("is" if count == 1 else "are", count, noun))
    else:
        line = str(result.get("headline") or NO_ANSWER_REPLY)

    named_events = []
    for event in events[:4] if isinstance(events, list) else []:
        if not isinstance(event, dict):
            continue
        parts = []
        if event.get("area"):
            parts.append("area %s" % event["area"])
        if event.get("anchor_name"):
            parts.append("junction %s" % event["anchor_name"])
        if event.get("road_name"):
            parts.append("road %s" % event["road_name"])
        severity = str(event.get("severity_class") or event.get("severity") or "").strip()
        if severity:
            parts.append("severity %s" % severity)
        if parts:
            named_events.append(", ".join(parts))
    if named_events:
        line += " Reported locations and severity: %s." % "; ".join(named_events)
    return line


def _retry_results_for_question(question, results, context=None, invocations=None):
    """Keep only evidence with a current-turn relationship to the question."""
    facts = _result_evidence(results)[-1] if results else []
    question_tokens = _content_tokens(question)
    question_entities = _entity_labels_in_text(question, facts)
    if not question_entities and context and _has_context_reference(question, context):
        question_entities = _entity_labels_in_text(
            " ".join(str(item) for item in context.get("places") or []), facts)
    selected = []
    indexed = list(enumerate(results or []))
    invocation_by_index = {}
    if invocations is not None:
        latest_by_call = {}
        for index, (result, invocation) in enumerate(zip(results or [], invocations)):
            invocation_by_index[index] = invocation
            key = (invocation.name,
                   json.dumps(invocation.arguments, sort_keys=True, default=str))
            latest_by_call[key] = index
        latest_indices = set(latest_by_call.values())
        indexed = [(index, result) for index, result in indexed
                   if index in latest_indices]

    for index, result in indexed:
        tool = str(result.get("tool") or "")
        if route_arguments(question) and tool in ("plan_route", "suggest_departure"):
            relevant = True
        elif location_argument(question) and tool == "get_location_traffic":
            relevant = True
        elif _journey_scoped_question(question, context) and tool in _JOURNEY_EVIDENCE_TOOLS:
            relevant = True
        else:
            result_text = " ".join(
                [tool.replace("_", " "), str(result.get("headline") or "")]
                + [str(item) for item in (result.get("details") or [])])
            labels = {
                _normalised_phrase(label)
                for fact in facts if fact.source == tool
                for label in ((fact.entity,) + fact.entity_aliases) if label
            }
            relevant = bool(
                (question_tokens & _content_tokens(result_text))
                or (question_entities and question_entities & labels))
        if relevant:
            selected_result = dict(result)
            invocation = invocation_by_index.get(index)
            if invocation is not None:
                selected_result["_tool_arguments"] = dict(invocation.arguments)
            selected.append(selected_result)
    return selected


def _grounding_retry_prompt(question, draft, reasons, results, context=None,
                            allow_tool_calls=False):
    """Restate the current request with bounded, relevant evidence for a no-tools retry."""
    relevant = results or []
    evidence = []
    seen = set()
    for result in relevant:
        item = {
            "tool": result.get("tool"),
            "availability": result.get("availability"),
            "headline": result.get("headline"),
            "details": list(result.get("details") or [])[:3],
            "data": result.get("data") or {},
        }
        if isinstance(result.get("_tool_arguments"), dict):
            item["arguments"] = result["_tool_arguments"]
        fingerprint = json.dumps(item, sort_keys=True, default=str)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        evidence.append(item)

    evidence_json = "[]"
    for list_limit in (_PROMPT_LIST_LIMIT, 5, 3, 1):
        compact = [_compact_for_prompt(item, list_limit) for item in evidence]
        evidence_json = json.dumps(compact, sort_keys=True, default=str)
        if len(evidence_json) <= _GROUNDING_RETRY_LIMIT_CHARS:
            break
    if len(evidence_json) > _GROUNDING_RETRY_LIMIT_CHARS:
        reduced = [{
                "tool": item.get("tool"),
                "availability": item.get("availability"),
                "headline": str(item.get("headline") or "")[:500],
                "details": [str(detail)[:500] for detail in item.get("details") or []][:1],
                "data": {"omitted": True, "reason": "retry evidence size limit"},
            } for item in evidence]
        while reduced:
            evidence_json = json.dumps(
                {"results": reduced, "omitted_result_count": len(evidence) - len(reduced)},
                sort_keys=True, default=str)
            if len(evidence_json) <= _GROUNDING_RETRY_LIMIT_CHARS:
                break
            reduced.pop()
        if not reduced:
            evidence_json = json.dumps({
                "results": [], "omitted_result_count": len(evidence),
                "omitted": "evidence exceeded retry size limit",
            })
    reason_text = ", ".join(dict.fromkeys(reasons or [])) or "answer_does_not_address_question"
    rejected_draft = str(draft or "")[:800]
    return (
        "Current user question (answer this request first): %s\n"
        "Validation feedback: %s. Revise the rejected draft below using the verified "
        "current-turn evidence. Do not repeat unsupported claims. %s\n"
        "Rejected draft: %s\n"
        "Verified tool evidence (JSON): %s"
        % (str(question or ""), reason_text,
           ("If evidence is missing, use only the necessary read-only tool."
            if allow_tool_calls else
            "Do not request more tools; if this evidence is insufficient, state that limitation."),
           rejected_draft, evidence_json)
    )


def _result_evidence(results):
    """Return the evidence, the structured facts and the journey signals a turn produced.

    ``facts`` is the structured view: every number becomes a :class:`GroundingFact` carrying the
    metric (unit + scope), the tool it came from and whether the source was fresh. ``numbers`` and
    ``typed_numbers`` are derived views kept for the checks that only need "is this figure anywhere
    in the data" and "is it in the right unit+scope bucket".
    """
    evidence_parts = []
    numbers = set()
    typed_numbers = {"delay": set(), "eta": set(), "total_eta": set(),
                     "baseline_eta": set(), "achieved_duration": set(),
                     "remaining_eta": set(),
                     "saving": set(), "distance": set(),
                     "speed": set(), "progress": set(), "horizon": set(),
                     "observed_speed": set(), "forecast_speed": set(),
                     "free_flow_speed": set(),
                     "journey_count": set(), "switch_count": set(),
                     "city_incident_count": set(), "active_incident_count": set(),
                     "severe_incident_count": set(), "moderate_incident_count": set(),
                     "route_incident_count": set(), "route_severe_incident_count": set(),
                     "route_moderate_incident_count": set(),
                     "location_incident_count": set(),
                     "location_severe_incident_count": set(),
                     "location_moderate_incident_count": set(),
                     "area_incident_count": set(), "area_severe_incident_count": set(),
                     "area_moderate_incident_count": set(),
                     "junction_incident_count": set(),
                     "junction_severe_incident_count": set(),
                     "junction_moderate_incident_count": set(),
                     "area_count": set(), "junction_count": set()}
    facts = []
    journey_ids = set()
    statuses = set()
    has_recommendation = False
    has_journey_result = False

    def record(metric, value, source, fresh, journey_id=None, entity=None,
               entity_aliases=(), route_key=None, route_rank=None, horizon_min=None):
        value = float(value)
        if metric in typed_numbers:
            typed_numbers[metric].add(value)
        facts.append(GroundingFact(metric=metric, value=value, unit=_METRIC_UNIT.get(metric, ""),
                                   scope=_METRIC_SCOPE.get(metric, metric), source=source,
                                   fresh=fresh, journey_id=journey_id, entity=entity,
                                   entity_aliases=tuple(entity_aliases), route_key=route_key,
                                   route_rank=route_rank, horizon_min=horizon_min))

    def place_name(value):
        if isinstance(value, dict):
            value = value.get("name") or value.get("label")
        return str(value).strip() if value else None

    def collect_numbers(value, key="", source="", fresh=True, journey_id=None,
                        entity=None, entity_aliases=(), route_key=None, route_rank=None,
                        horizon_min=None):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            numbers.add(float(value))
            metric = {
                "eta_delta_min": "delay", "delay_min": "delay",
                "eta_min": "eta", "total_eta_min": "total_eta",
                "baseline_eta_min": "baseline_eta",
                "remaining_eta_min": "remaining_eta",
                "achieved_total_min": "achieved_duration",
                "gain_min": "saving", "gain_pct": "saving",
                "progress_pct": "progress", "forecast_horizon_min": "horizon",
                "journey_count": "journey_count", "switch_count": "switch_count",
                "event_count": "city_incident_count",
                "active_count": "active_incident_count",
                "severe_incident_count": "severe_incident_count",
                "moderate_incident_count": "moderate_incident_count",
                "area_count": "area_count",
                "incidents_ahead": "route_incident_count",
                "affected_junction_count": "junction_count",
                "total_length_km": "distance", "remaining_km": "distance",
                "turn_off_after_km": "distance",
                "avg_current_speed_kmh": "observed_speed",
                "avg_free_flow_speed_kmh": "free_flow_speed",
                "avg_predicted_speed_kmh": "forecast_speed",
                # On-demand route / forecast / place tools.
                "mean_speed_kmh": "speed",
                "current_kmh": "observed_speed", "predicted_kmh": "forecast_speed",
                "reference_kmh": "free_flow_speed", "mean_predicted_kmh": "forecast_speed",
                "avg_delay_min_per_km": "delay",
                "pct_heavy": "progress", "pct_moderate": "progress", "pct_free": "progress",
                "route_coverage_pct": "progress", "sensor_coverage_pct": "progress",
                "horizon_min": "horizon", "max_horizon_min": "horizon",
                "horizons_min": "horizon",
                "incident_count": "route_incident_count",
            }.get(key)
            if metric:
                if key == "incident_count":
                    if source in ("plan_route", "suggest_departure"):
                        metric = "route_incident_count"
                    elif source == "get_location_traffic":
                        metric = "location_incident_count"
                    else:
                        metric = "city_incident_count"
                record(metric, value, source, fresh, journey_id, entity, entity_aliases,
                       route_key, route_rank, horizon_min)
                if metric in ("observed_speed", "forecast_speed", "free_flow_speed"):
                    typed_numbers["speed"].add(float(value))
            else:
                record("untyped", value, source, fresh, journey_id, entity, entity_aliases,
                       route_key, route_rank, horizon_min)
        elif isinstance(value, dict):
            current_journey_id = str(value.get("journey_id") or journey_id or "") or None
            current_entity = entity
            aliases = list(entity_aliases)
            place = place_name(value.get("place"))
            if place:
                current_entity = place
                aliases.append(place)
            area = place_name(value.get("area"))
            if area:
                aliases.append(area)
                if current_entity is None:
                    current_entity = area
            for name_key in ("anchor_name", "junction_name", "road_name"):
                name = place_name(value.get(name_key))
                if name:
                    aliases.append(name)
                    if current_entity is None:
                        current_entity = name
            if ("junction_id" in value or "anchor_junction_id" in value) and value.get("name"):
                name = str(value["name"]).strip()
                aliases.append(name)
                if current_entity is None:
                    current_entity = name
            origin = place_name(value.get("origin"))
            destination = place_name(value.get("destination"))
            current_route_key = route_key
            if origin and destination:
                current_route_key = "%s>%s" % (
                    _normalised_phrase(origin), _normalised_phrase(destination))
                aliases.extend((origin, destination))
                if current_entity is None:
                    current_entity = "%s to %s" % (origin, destination)
            current_route_rank = route_rank
            if value.get("rank") is not None:
                try:
                    current_route_rank = int(value["rank"])
                except (TypeError, ValueError):
                    pass
            current_horizon = horizon_min
            for horizon_key in ("horizon_min", "forecast_horizon_min",
                                "predicted_speed_horizon_min"):
                horizon = value.get(horizon_key)
                if isinstance(horizon, (int, float)) and not isinstance(horizon, bool):
                    current_horizon = float(horizon)
                    break
            unique_aliases = tuple(dict.fromkeys(
                item for item in aliases if item and len(_normalised_phrase(item)) >= 3))
            for item_key, item in value.items():
                collect_numbers(item, str(item_key), source, fresh, current_journey_id,
                                current_entity, unique_aliases, current_route_key,
                                current_route_rank, current_horizon)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect_numbers(item, key, source, fresh, journey_id, entity,
                                entity_aliases, route_key, route_rank, horizon_min)
        elif isinstance(value, str):
            for match in _NUMBER_RE.finditer(value):
                try:
                    number = float(match.group(0).rstrip("%"))
                    numbers.add(number)
                    if key == "rationale":
                        metric = _numeric_metric(value, match.start(), match.end())
                        record(metric or "untyped", number, source, fresh, journey_id,
                               entity, entity_aliases, route_key, route_rank, horizon_min)
                except ValueError:
                    continue

    def journey_evidence(item):
        return {key: value for key, value in item.items()
                if key not in ("origin_coordinates", "destination_coordinates")}

    for result in results:
        tool = str(result.get("tool") or "")
        fresh = bool(result.get("ok", True)
                     and result.get("availability") not in ("missing", "stale", "unavailable"))
        has_journey_result = has_journey_result or result.get("tool") in (
            "get_journey", "get_journeys", "get_route_recommendations")
        data = result.get("data") or {}
        evidence_parts.extend([str(result.get("headline") or "")])
        evidence_parts.extend(str(item) for item in (result.get("details") or []))
        evidence_data = data
        if result.get("tool") in ("get_journey", "get_journeys"):
            journey_items = ([data["journey"]] if isinstance(data.get("journey"), dict) else
                             data.get("journeys") or [])
            fresh_items = [item for item in journey_items
                           if isinstance(item, dict) and not item.get("stale")]
            if "journey" in data:
                evidence_data = {"journey": journey_evidence(fresh_items[0])} if fresh_items else {}
            elif "journeys" in data:
                evidence_data = {"journey_count": data.get("journey_count", 0),
                                 "journeys": [journey_evidence(item) for item in fresh_items]}
            else:
                evidence_data = data
        elif result.get("tool") == "get_route_recommendations":
            evidence_data = dict(data)
            evidence_data["decisions"] = [
                item for item in data.get("decisions") or []
                if isinstance(item, dict) and not item.get("stale")
            ]
        evidence_parts.append(str(evidence_data))
        place_aliases = []
        place = evidence_data.get("place")
        if isinstance(place, dict):
            place_aliases.extend(str(place[key]).strip() for key in ("name", "area")
                                 if place.get(key))
        collect_numbers(evidence_data, source=tool, fresh=fresh,
                        entity_aliases=tuple(place_aliases))

        incident_events = (evidence_data.get("events") or evidence_data.get("incidents")
                           or [])
        def event_severity(event):
            value = str(event.get("severity_class") or event.get("severity") or "").lower()
            if value in ("high", "heavy", "severe", "critical"):
                return "severe"
            if value in ("moderate", "medium"):
                return "moderate"
            return None

        if (tool in ("get_incidents", "get_location_traffic", "get_areas_to_avoid")
                and isinstance(incident_events, list)):
            grouped = {
                "area": {},
                "junction": {},
            }

            def increment(group, label, severity):
                if not label:
                    return
                label = str(label).strip()
                item = grouped[group].setdefault(
                    label, {"total": 0, "severe": 0, "moderate": 0})
                item["total"] += 1
                if severity:
                    item[severity] += 1

            for event in incident_events:
                if not isinstance(event, dict):
                    continue
                severity = event_severity(event)
                increment("area", event.get("area"), severity)
                junction_names = [event.get("anchor_name")]
                junction_names.extend(
                    item.get("name") for item in event.get("affected_junctions") or []
                    if isinstance(item, dict))
                for name in set(str(item).strip() for item in junction_names if item):
                    increment("junction", name, severity)

            complete_group_totals = tool in ("get_incidents", "get_location_traffic")
            for scope, groups in grouped.items():
                for label, counts in groups.items():
                    aliases = tuple(dict.fromkeys((label,) + tuple(place_aliases)))
                    for severity in ("total", "severe", "moderate"):
                        if severity == "total" and not complete_group_totals:
                            continue
                        metric_suffix = ("incident_count" if severity == "total"
                                         else "%s_incident_count" % severity)
                        metric = "%s_%s" % (scope, metric_suffix)
                        value = counts[severity]
                        numbers.add(float(value))
                        record(metric, value, tool, fresh, entity=label,
                               entity_aliases=aliases)

            if tool == "get_location_traffic":
                place_entity = place.get("name") if isinstance(place, dict) else None
                location_aliases = tuple(dict.fromkeys(place_aliases))
                for severity in ("severe", "moderate"):
                    count = sum(1 for event in incident_events
                                if isinstance(event, dict)
                                and event_severity(event) == severity)
                    numbers.add(float(count))
                    record("location_%s_incident_count" % severity, count, tool, fresh,
                           entity=place_entity, entity_aliases=location_aliases)
        elif (tool in ("plan_route", "suggest_departure")
              and isinstance(incident_events, list)):
            origin = place_name(evidence_data.get("origin"))
            destination = place_name(evidence_data.get("destination"))
            route_key = ("%s>%s" % (_normalised_phrase(origin),
                                    _normalised_phrase(destination))
                         if origin and destination else None)
            route_aliases = tuple(item for item in (origin, destination) if item)
            for severity in ("severe", "moderate"):
                count = sum(1 for event in incident_events
                            if isinstance(event, dict) and event_severity(event) == severity)
                numbers.add(float(count))
                record("route_%s_incident_count" % severity, count, tool, fresh,
                       entity=("%s to %s" % (origin, destination)
                               if origin and destination else None),
                       entity_aliases=route_aliases, route_key=route_key)

        for key in ("journey",):
            item = evidence_data.get(key)
            if isinstance(item, dict):
                if item.get("journey_id"):
                    journey_ids.add(str(item["journey_id"]))
                if item.get("journey_state"):
                    statuses.add(str(item["journey_state"]).lower())
        for key in ("journeys", "recommendations", "decisions"):
            for item in evidence_data.get(key) or []:
                if not isinstance(item, dict):
                    continue
                if item.get("journey_id"):
                    journey_ids.add(str(item["journey_id"]))
                if item.get("journey_state"):
                    statuses.add(str(item["journey_state"]).lower())
                if isinstance(item.get("alternative"), dict):
                    has_recommendation = True
        if isinstance(evidence_data.get("recommendations"), list) \
                and evidence_data["recommendations"]:
            has_recommendation = any(
                isinstance(item, dict) and isinstance(item.get("alternative"), dict)
                for item in evidence_data["recommendations"])
    evidence = "\n".join(evidence_parts).lower()
    for match in _NUMBER_RE.finditer(evidence):
        try:
            numbers.add(float(match.group(0).rstrip("%")))
        except ValueError:
            continue
    facts = list(dict.fromkeys(facts))
    return (evidence, numbers, typed_numbers, journey_ids, statuses, has_recommendation,
            has_journey_result, facts)


def _has_positive_claim(text, terms):
    for match in re.finditer(r"\b(?:%s)\b" % "|".join(terms), text, re.IGNORECASE):
        prefix = text[max(0, match.start() - 24):match.start()]
        if not re.search(r"\b(?:no|not|isn't|aren't|never|without)\s+(?:any\s+)?$", prefix,
                         re.IGNORECASE):
            return True
    return False


# "forecasts cover +5 to +30 minutes": a forecast word followed closely by a coverage verb marks the
# numbers as forecast horizons rather than ETAs. Kept narrow so an ETA that merely mentions a
# forecast nearby still reads as an ETA.
_HORIZON_COVER_RE = re.compile(
    r"\bforecast\w*\b[^.!?]{0,24}\b(?:cover\w*|span\w*|extend\w*|up\s+to|run\w*|go(?:es)?\s+out)\b",
    re.IGNORECASE)


def _incident_scope_metric(metric, text, question=None, facts=None, context=None):
    if (_CITYWIDE_SCOPE_RE.search(text or "")
            or _CITYWIDE_SCOPE_RE.search(question or "")):
        return metric
    severity_suffix = ("severe_incident_count" if metric == "severe_incident_count"
                       else "moderate_incident_count"
                       if metric == "moderate_incident_count" else "incident_count")
    scope_text = "%s %s" % (text or "", question or "")
    explicit_scope = None
    if re.search(r"\bjunctions?\b", scope_text, re.IGNORECASE):
        explicit_scope = "junction"
    elif re.search(r"\bareas?\b", scope_text, re.IGNORECASE):
        explicit_scope = "area"
    elif location_argument(text or "") or location_argument(question or ""):
        explicit_scope = "location"
    if explicit_scope:
        requested_metric = "%s_%s" % (explicit_scope, severity_suffix)
    else:
        requested_metric = metric
    local_facts = [fact for fact in facts or []
                   if fact.metric in _LOCAL_INCIDENT_METRICS and fact.fresh]
    if not local_facts:
        return requested_metric
    labels = _entity_labels_in_text(text or "", local_facts)
    if not labels:
        labels = _entity_labels_in_text(question or "", local_facts)
    if not labels and context and _has_context_reference(question or "", context):
        labels = _entity_labels_in_text(
            " ".join(str(item) for item in context.get("places") or []), local_facts)
    if not labels:
        return metric
    matching = [fact for fact in local_facts if _fact_matches_labels(fact, labels)]
    if not matching:
        return requested_metric
    if explicit_scope:
        if any(fact.metric == requested_metric for fact in matching):
            return requested_metric

    scopes = {
        "location": "location_%s" % severity_suffix,
        "area": "area_%s" % severity_suffix,
        "junction": "junction_%s" % severity_suffix,
    }
    candidates = [fact for fact in matching if fact.metric in scopes.values()]
    if not candidates:
        return metric

    def specificity(fact):
        aliases = (fact.entity,) + fact.entity_aliases
        return max((len(_normalised_phrase(alias).split())
                    for alias in aliases if _normalised_phrase(alias) in labels), default=0)

    most_specific = max(specificity(fact) for fact in candidates)
    candidates = [fact for fact in candidates if specificity(fact) == most_specific]
    if any(fact.metric == scopes["location"] for fact in candidates):
        return scopes["location"]
    return candidates[0].metric


def _numeric_metric(text, number_start, number_end, question=None, facts=None, context=None):
    before = text[:number_start].lower()
    after = text[number_end:].lower()
    nearby = before[-24:] + " " + after[:24]
    number_text = text[number_start:number_end]
    if (number_text.startswith("+")
            and re.match(r"\s*(?:min|minute)s?\b", after)):
        return "horizon"

    def nearby_speed_metric():
        left = before[-80:]
        separators = list(re.finditer(r"\b(?:vs\.?|versus)\b", left))
        if separators:
            left = left[separators[-1].end():]
        right = after[:80]
        separators = list(re.finditer(r"\b(?:vs\.?|versus)\b", right))
        if separators:
            right = right[:separators[0].start()]
        right = re.split(r"[,;.!?\n]", right, maxsplit=1)[0]
        labels = (
            ("observed_speed", r"\b(?:observed|current|tomtom)\b"),
            ("forecast_speed", r"\b(?:forecast|predicted|dcrnn)\b"),
            ("free_flow_speed", r"\bfree[- ]flow\b"),
        )
        candidates = [
            (len(left) - match.end(), metric)
            for metric, pattern in labels for match in re.finditer(pattern, left)
        ]
        candidates.extend(
            (match.start(), metric)
            for metric, pattern in labels for match in re.finditer(pattern, right)
        )
        return min(candidates)[1] if candidates else "speed"

    if re.match(r"\s*(?:km/h|mph)\b", after):
        return nearby_speed_metric()
    if re.match(r"\s*(?:km|kilomet(?:er|re)s?|miles?)\b", after):
        return "distance"
    if (re.search(r"\b(?:delay|delayed|late|behind|later|earlier)\b", nearby)
            or re.search(r"\b(?:after|before)\b.{0,24}"
                         r"\b(?:baseline|promise|expected|schedule)\b", nearby)):
        return "delay"
    if re.search(r"\b(?:saving|save|saved|gain|faster|slower|quicker|shorter|longer)\b", nearby):
        return "saving"
    if number_text.endswith("%") or re.match(r"\s*%", after):
        return "progress"
    incident_context = before[-80:] + " " + after[:80]
    if re.search(r"\b(?:incident|accident|jam|closure|hazard)s?\b", nearby):
        on_route = bool(re.search(
            r"\b(?:ahead|route|journey|path|in\s+front|on\s+the\s+road)\b",
            incident_context))
        if on_route and re.search(r"\b(?:severe|high[- ]severity)\b", incident_context):
            return "route_severe_incident_count"
        if on_route and re.search(r"\bmoderate\b", incident_context):
            return "route_moderate_incident_count"
        if on_route:
            return "route_incident_count"
        if re.search(r"\b(?:severe|high[- ]severity)\b", incident_context):
            metric = "severe_incident_count"
        elif re.search(r"\bmoderate\b", incident_context):
            metric = "moderate_incident_count"
        elif re.search(r"\bactive\b", incident_context):
            metric = "active_incident_count"
        else:
            metric = "city_incident_count"
        if metric in ("city_incident_count", "active_incident_count",
                      "severe_incident_count", "moderate_incident_count"):
            return _incident_scope_metric(
                metric, _claim_sentence(text, number_start, number_end),
                question, facts, context)
        return metric
    if re.search(r"\bcongestion\s+event(?:s|\(s\))?\b", nearby):
        on_route = bool(re.search(
            r"\b(?:ahead|route|journey|path|in\s+front|on\s+the\s+road)\b",
            incident_context))
        if on_route and re.search(r"\b(?:severe|high[- ]severity)\b", incident_context):
            return "route_severe_incident_count"
        if on_route and re.search(r"\bmoderate\b", incident_context):
            return "route_moderate_incident_count"
        if on_route:
            return "route_incident_count"
        if re.search(r"\b(?:severe|high[- ]severity)\b", incident_context):
            metric = "severe_incident_count"
        elif re.search(r"\bmoderate\b", incident_context):
            metric = "moderate_incident_count"
        elif re.search(r"\bactive\b", incident_context):
            metric = "active_incident_count"
        else:
            metric = "city_incident_count"
        if metric in ("city_incident_count", "active_incident_count",
                      "severe_incident_count", "moderate_incident_count"):
            return _incident_scope_metric(
                metric, _claim_sentence(text, number_start, number_end),
                question, facts, context)
        return metric
    if re.search(r"\bareas?\b", nearby):
        return "area_count"
    if re.search(r"\b(?:affected\s+)?junctions?\b", nearby):
        return "junction_count"
    if (re.search(r"\b(?:remaining|left)\s+(?:travel\s+)?"
                  r"(?:eta|arrival(?:\s+time)?|time)\s*(?:(?:is|of|:)\s*)?$",
                  before[-40:])
            or re.search(r"\b(?:eta|arrival(?:\s+time)?|time)\s+"
                         r"(?:remaining|left)\s*$", before[-32:])
            or re.search(r"\b(?:remaining|left)\s*(?:(?:is|of|:)\s*)?$", before[-24:])
            or re.match(r"\s*min(?:ute)?s?\s+(?:left|remain(?:s|ing)?|to\s+go)\b", after)):
        return "remaining_eta"
    if re.search(r"\b(?:speed|km/h)\b", nearby):
        return nearby_speed_metric()
    if re.search(r"\bprogress\b", nearby):
        return "progress"
    # A forecast/horizon mention wins over the bare "N minutes" reading below: "forecasts cover
    # +5 to +30 minutes" is a forecast horizon, not an ETA, and mis-tagging it as one was what made
    # a system-status answer fail grounding with numeric_value_mismatched_metric_eta. The keyword is
    # sought in a wider window than ``nearby`` because "forecasts" can fall just outside it -- the
    # earlier 24-char window truncated it to "recasts", so the last number of a horizon list ("...
    # 10 and 15 minutes") was still read as an ETA. The wider window is paired with a coverage verb
    # ("forecasts cover/span") so a genuine ETA that merely sits near the word "forecast" is not
    # swept up.
    if (re.search(r"\bhorizons?\b", nearby)
            or _HORIZON_COVER_RE.search(before[-80:] + " " + after[:24])
            or (number_text.startswith("+")
                and re.match(r"\s*(?:min|minute)s?\b", after))
            or (re.search(r"\b(?:forecast|predicted|dcrnn)\b", before[-64:])
                and re.match(r"\s*(?:min|minute)s?\b", after))):
        return "horizon"
    sentence_start = max(
        text.rfind(mark, 0, number_start) for mark in (".", "!", "?", ";", "\n")) + 1
    sentence_ends = [position for mark in (".", "!", "?", ";", "\n")
                     for position in (text.find(mark, number_end),) if position >= 0]
    sentence_end = min(sentence_ends) if sentence_ends else len(text)
    left = text[max(sentence_start, number_start - 96):number_start]
    right = text[number_end:min(sentence_end, number_end + 64)]
    eta_labels = (
        ("baseline_eta", 0,
         r"\b(?:baseline|original|scheduled)\s+(?:eta|arrival(?:\s+time)?|travel\s+time)\b"
         r"|\b(?:baseline|original|scheduled)\b"),
        ("achieved_duration", 1,
         r"\b(?:achieved|actual|elapsed)\s+(?:(?:journey|trip)\s+)?"
         r"(?:total\s+)?(?:duration|travel\s+time)\b"
         r"|\b(?:achieved|actual|elapsed)\b"),
        ("total_eta", 2,
         r"\btotal\s+(?:eta|arrival(?:\s+time)?|travel\s+time)\b"),
        ("remaining_eta", 3,
         r"\b(?:remaining|left)\s+(?:travel\s+)?"
         r"(?:eta|arrival(?:\s+time)?|time)\b|\b(?:remaining|left)\b"),
        ("eta", 4, r"\b(?:current\s+)?(?:eta|arrival(?:\s+time)?|travel\s+time)\b"),
    )
    eta_candidates = []
    for metric, priority, pattern in eta_labels:
        eta_candidates.extend(
            (len(left) - match.end(), priority, metric)
            for match in re.finditer(pattern, left, re.IGNORECASE))
        eta_candidates.extend(
            (match.start(), priority, metric)
            for match in re.finditer(pattern, right, re.IGNORECASE))
    if eta_candidates:
        distance, _, metric = min(eta_candidates)
        if distance <= 40:
            return metric
    if (re.search(r"\b(?:eta|arrival|arrive|travel\s+time)\b", before[-22:])
            or re.match(r"\s*min(?:ute)?s?\b", after)):
        return "eta"
    if re.search(r"\bjourneys?\b", nearby):
        return "journey_count"
    if re.search(r"\bswitch(?:es)?\b", nearby):
        return "switch_count"
    return None


def _contains_specific_live_claim(text):
    if JOURNEY_ID_RE.search(text) or _NUMBER_RE.search(text):
        return True
    for word in _NUMBER_WORDS:
        match = re.search(r"\b%s\b" % word, text, re.IGNORECASE)
        if match and _numeric_metric(text, match.start(), match.end()):
            return True
    if re.search(r"\b(?:no|zero|none)\s+(?:(?:active|current|traffic|alternative)\s+)*"
                 r"(?:incidents?|journeys?|routes?|switch(?:es)?)\b", text, re.IGNORECASE):
        return True
    if (_ALTERNATIVE_CLAIM_RE.search(text) or _FASTEST_CLAIM_RE.search(text)
            or _ROUTE_INCIDENT_CLAIM_RE.search(text) or _ROUTE_NAME_RE.search(text)):
        return True
    if _CITY_INCIDENT_CLAIM_RE.search(text):
        return True
    if _SYSTEM_STATUS_CLAIM_RE.search(text):
        return True
    if any(_has_positive_claim(text, (term,)) for term in
           ("active", "ongoing", "completed", "complete", "arrived", "finished", "expired")):
        return True
    return any(re.search(r"\b%s\b" % re.escape(term), text, re.IGNORECASE)
               for term in ("heavy", "moderate", "free-flow", "congested", "blocked",
                            "accident", "slowdown", "slow", "smooth"))


def _route_evidence_used(text, results):
    """True when the answer draws on the planned route's figures, names or limitation.

    The relevance half of grounding for a route question: an answer that names the route's ETA,
    distance, one of its endpoints, or honestly states a limitation is on-topic. An answer that
    instead talks only about monitored journeys is not -- it may be perfectly accurate and still
    dodge the question that was asked.
    """
    route_numbers = set()
    route_names = set()
    for result in results:
        if result.get("tool") != "plan_route":
            continue
        data = result.get("data") or {}
        for key in ("eta_min", "total_eta_min", "total_length_km"):
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                route_numbers.add(float(value))
        for route in data.get("routes") or []:
            if isinstance(route, dict):
                for key in ("eta_min", "total_eta_min", "total_length_km"):
                    value = route.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        route_numbers.add(float(value))
        for key in ("origin", "destination"):
            place = data.get(key)
            if isinstance(place, dict) and place.get("name"):
                route_names.add(str(place["name"]).lower())
    for match in _NUMBER_RE.finditer(text or ""):
        try:
            value = float(match.group(0).rstrip("%"))
        except ValueError:
            continue
        if any(_numbers_match(value, supported) for supported in route_numbers):
            return True
    lowered = (text or "").lower()
    if any(name in lowered for name in route_names):
        return True
    return bool(re.search(
        r"\b(?:route|distance|eta|travel\s+time|drive|min|minutes?|km|km/h|faster|slower)\b",
        lowered))


_JOURNEY_EVIDENCE_TOOLS = frozenset({
    "get_journey", "get_journeys", "get_route_recommendations",
})
_ROUTE_ESTIMATE_TOOLS = frozenset({"plan_route", "suggest_departure"})
_JOURNEY_REFERENCE_RE = re.compile(
    r"\b(?:my|your|monitored|current)\s+(?:journey|trip|route|eta|progress|arrival)\b|"
    r"\b(?:journey|trip)\s+(?:eta|progress|status|delay)\b",
    re.IGNORECASE)


def _journey_scoped_question(question, context=None):
    if not question or route_arguments(question) or location_argument(question):
        return False
    explicit = bool(_JOURNEY_REFERENCE_RE.search(question)
                    or JOURNEY_ID_RE.search(question)
                    or _route_specific_incident_question(question))
    if explicit:
        return True
    if (context and context.get("last_intent") not in (None, "journey")
            and _has_context_reference(question, context)):
        return False
    if context and _selected_journey_id(context) and _has_context_reference(question, context):
        return True
    return detect_intent(question) == "journey"


def _journey_records(results):
    """Fresh, authoritative journey records included in the current turn's tool results."""
    records = []
    for result in results:
        if result.get("tool") not in _JOURNEY_EVIDENCE_TOOLS:
            continue
        data = result.get("data") or {}
        candidates = ([data["journey"]] if isinstance(data.get("journey"), dict) else
                      data.get("journeys") or data.get("decisions") or [])
        records.extend(item for item in candidates
                       if isinstance(item, dict) and not item.get("stale"))
    return records


def _journey_endpoint(item, endpoint):
    value = item.get(endpoint)
    if isinstance(value, dict):
        value = value.get("name") or value.get("label")
    if not value:
        value = item.get(endpoint + "_name")
    return str(value).strip() if value else None


def _journey_route_pair(text):
    pair = route_arguments(text)
    if pair:
        return pair
    match = re.search(
        r"\b(?:my|your|monitored|current)\s+(?:monitored\s+)?(?:journey|trip|route)\b"
        r"[^,.?!]{0,24}\b(?P<origin>[A-Za-z][^,.?!]*?)\s+to\s+"
        r"(?P<destination>[A-Za-z][^,.?!]*?)(?=\s+(?:with|has|is|eta|taking|at|and)\b"
        r"|[,.?!]|$)",
        text or "", re.IGNORECASE)
    if not match:
        return None
    return tuple(value.strip(" .,!") for value in
                 (match.group("origin"), match.group("destination")))


def _entity_labels_in_text(text, facts):
    normalized = _normalised_phrase(text)
    if not normalized:
        return set()
    labels = set()
    for fact in facts:
        for label in (fact.entity,) + fact.entity_aliases:
            phrase = _normalised_phrase(label)
            if phrase and re.search(r"(?:^|\s)%s(?:\s|$)" % re.escape(phrase), normalized):
                labels.add(phrase)
    return labels


def _fact_matches_labels(fact, labels):
    if not labels:
        return True
    fact_labels = {_normalised_phrase(fact.entity)} if fact.entity else set()
    fact_labels.update(_normalised_phrase(item) for item in fact.entity_aliases)
    return bool(fact_labels & labels)


def _claim_sentence(text, start, end):
    left = max(text.rfind(mark, 0, start) for mark in (".", "!", "?", "\n")) + 1
    right_candidates = []
    for mark in (".", "!", "?", "\n"):
        position = text.find(mark, end)
        if position >= 0:
            right_candidates.append(position)
    right = min(right_candidates) if right_candidates else len(text)
    return text[left:right]


def _sentence_horizon(sentence):
    for match in _NUMBER_RE.finditer(sentence or ""):
        if _numeric_metric(sentence, match.start(), match.end()) == "horizon":
            try:
                return float(match.group(0).rstrip("%"))
            except ValueError:
                return None
    return None


def _metric_facts_support(value, metric, facts, question, selected_journey_id,
                          claim_text="", context=None):
    candidates = [fact for fact in facts if fact.metric == metric and fact.fresh]
    if route_arguments(question):
        requested = tuple(_normalised_phrase(item) for item in route_arguments(question))
        route_key = ">".join(requested)
        candidates = [fact for fact in candidates
                      if fact.source in _ROUTE_ESTIMATE_TOOLS and fact.route_key == route_key]
    elif _journey_scoped_question(question, context):
        if metric == "journey_count":
            candidates = [fact for fact in candidates if fact.source == "get_journeys"]
            return any(_numbers_match(value, fact.value) for fact in candidates)
        candidates = [fact for fact in candidates
                      if fact.source in _JOURNEY_EVIDENCE_TOOLS]
        requested_id = selected_journey_id
        match = JOURNEY_ID_RE.search(question or "")
        if match:
            requested_id = match.group(1)
        if not requested_id:
            ids = {fact.journey_id for fact in candidates if fact.journey_id}
            requested_id = next(iter(ids)) if len(ids) == 1 else None
        candidates = [fact for fact in candidates
                      if requested_id and fact.journey_id == requested_id]
    requested_labels = _entity_labels_in_text(question, facts)
    if not requested_labels and context and _has_context_reference(question, context):
        requested_labels = _entity_labels_in_text(
            " ".join(str(item) for item in context.get("places") or []), facts)
    if not requested_labels:
        requested_labels = _entity_labels_in_text(claim_text, facts)
    claim_labels = _entity_labels_in_text(claim_text, facts)
    entity_scoped_metrics = {
        "delay", "eta", "remaining_eta", "saving", "distance", "speed",
        "observed_speed", "forecast_speed", "free_flow_speed", "progress",
        "total_eta", "baseline_eta", "achieved_duration",
        "location_incident_count", "location_severe_incident_count",
        "location_moderate_incident_count", "area_incident_count",
        "area_severe_incident_count", "area_moderate_incident_count",
        "junction_incident_count", "junction_severe_incident_count",
        "junction_moderate_incident_count",
    }
    if requested_labels:
        candidates = [fact for fact in candidates
                      if _fact_matches_labels(fact, requested_labels)
                      or (fact.entity is None and metric not in entity_scoped_metrics)]
    if claim_labels and metric in entity_scoped_metrics:
        candidates = [fact for fact in candidates if _fact_matches_labels(fact, claim_labels)]
    elif metric in entity_scoped_metrics:
        distinct_entities = {fact.entity for fact in candidates if fact.entity}
        if len(distinct_entities) > 1:
            candidates = []

    requested_horizon = _sentence_horizon(claim_text)
    if requested_horizon is None:
        requested_horizon = _sentence_horizon(question or "")
    if requested_horizon is not None and metric == "forecast_speed":
        candidates = [fact for fact in candidates
                      if fact.horizon_min is not None
                      and _numbers_match(requested_horizon, fact.horizon_min)]
    return any(_numbers_match(value, fact.value) for fact in candidates)


def _untyped_facts_support(value, facts, question, selected_journey_id, claim_text, context):
    candidates = [fact for fact in facts
                  if fact.metric == "untyped" and fact.fresh
                  and _numbers_match(value, fact.value)]
    if route_arguments(question):
        route_key = ">".join(_normalised_phrase(item) for item in route_arguments(question))
        candidates = [fact for fact in candidates if fact.route_key == route_key]
    elif _journey_scoped_question(question, context):
        requested_id = selected_journey_id
        match = JOURNEY_ID_RE.search(question or "")
        if match:
            requested_id = match.group(1)
        candidates = [fact for fact in candidates
                      if requested_id and fact.journey_id == requested_id]
    requested_labels = _entity_labels_in_text(question, facts)
    if not requested_labels and context and _has_context_reference(question, context):
        requested_labels = _entity_labels_in_text(
            " ".join(str(item) for item in context.get("places") or []), facts)
    if not requested_labels:
        requested_labels = _entity_labels_in_text(claim_text, facts)
    if requested_labels:
        candidates = [fact for fact in candidates
                      if _fact_matches_labels(fact, requested_labels)]
    elif len({fact.entity for fact in candidates if fact.entity}) > 1:
        candidates = []
    return bool(candidates)


def _content_tokens(text):
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", str(text or "").casefold()):
        if token in _GROUNDING_STOP_WORDS or len(token) < 3:
            continue
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("es") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.add(token)
    return tokens


def _question_relevance_matches(text, question, results, facts, context=None):
    question_tokens = _content_tokens(question)
    answer_tokens = _content_tokens(text)
    answer_entities = _entity_labels_in_text(text, facts)
    if detect_intent(question) == "incidents":
        names = {str(result.get("tool") or "") for result in results or []}
        if (_route_specific_incident_question(question)
                and names & _JOURNEY_EVIDENCE_TOOLS
                and _ROUTE_INCIDENT_CLAIM_RE.search(text or "")):
            return True
        local_scope = bool(re.search(
            r"\b(?:near|around|within|area|junction|road|street)\b",
            question or "", re.IGNORECASE))
        question_entities = _entity_labels_in_text(question, facts)
        answer_entities = _entity_labels_in_text(text, facts)
        if (local_scope and "get_location_traffic" in names
                and question_entities & answer_entities
                and _CITY_INCIDENT_CLAIM_RE.search(text or "")):
            return True
        if (not _route_specific_incident_question(question)
                and "get_incidents" in names
                and _CITY_INCIDENT_CLAIM_RE.search(text or "")):
            return True
    if _journey_scoped_question(question, context):
        selected_id = _selected_journey_id(context)
        selected_facts = [fact for fact in facts
                          if fact.source in _JOURNEY_EVIDENCE_TOOLS
                          and (not selected_id or fact.journey_id == selected_id)]
        journey_language = bool(re.search(
            r"\b(?:journey|trip|route|eta|arrival|arrive|progress|delay|remaining|"
            r"active|completed|arrived|status)\b", text or "", re.IGNORECASE))
        if selected_facts and journey_language:
            selected_labels = {
                _normalised_phrase(label)
                for fact in selected_facts
                for label in ((fact.entity,) + fact.entity_aliases)
                if label
            }
            if (not selected_labels or selected_labels & answer_entities
                    or JOURNEY_ID_RE.search(text or "")):
                return True
    if location_argument(question):
        requested = _normalised_phrase(location_argument(question))
        question_entities = _entity_labels_in_text(question, facts)
        if requested:
            question_entities.add(requested)
        if not (question_entities & answer_entities):
            return False
        return bool(question_tokens & answer_tokens) or bool(question_entities & answer_entities)

    if question_tokens & answer_tokens:
        return True

    for result in results or []:
        source = str(result.get("tool") or "")
        result_text = " ".join(
            [str(result.get("headline") or "")]
            + [str(item) for item in (result.get("details") or [])]
            + [source.replace("_", " ")])
        if not (question_tokens & _content_tokens(result_text)):
            continue
        source_entities = {
            _normalised_phrase(label)
            for fact in facts if fact.source == source
            for label in ((fact.entity,) + fact.entity_aliases)
            if label
        }
        if source_entities & answer_entities:
            return True

    if _has_context_reference(question, context):
        context_places = _entity_labels_in_text(
            " ".join(str(item) for item in (context or {}).get("places") or []), facts)
        if context_places & answer_entities:
            return True
    return False


def _answer_uses_question_scope(text, question, results, facts=None, context=None):
    """Reject an answer that does not address the latest request, even if its facts are true."""
    if not question:
        return True
    if facts is None:
        facts = _result_evidence(results or [])[-1]
    names = {str(result.get("tool") or "") for result in results}
    if (not names.intersection(_SOURCE_TOOLS)
            and not route_arguments(question) and not location_argument(question)
            and _intent_for_turn(question, context) is None):
        return True
    if (not names.intersection(_SOURCE_TOOLS) and "?" in str(text or "")
            and not _contains_specific_live_claim(text)):
        return True
    monitored_journey_claim = bool(re.search(
        r"\b(?:my|your|monitored|current)\s+(?:monitored\s+)?(?:journey|trip)\b",
        text or "", re.IGNORECASE))
    if monitored_journey_claim and not _journey_scoped_question(question, context):
        return False

    if route_arguments(question):
        scope_ok = "plan_route" in names and _route_evidence_used(text, results)
        return scope_ok and _question_relevance_matches(text, question, results, facts, context)
    place = location_argument(question)
    if place:
        location_facts = [fact for fact in facts
                          if fact.source == "get_location_traffic" and fact.fresh]
        aliases = { _normalised_phrase(label) for fact in location_facts
                    for label in ((fact.entity,) + fact.entity_aliases) if label }
        claim_place = location_argument(text)
        answer_entities = _entity_labels_in_text(text, location_facts)
        question_entities = _entity_labels_in_text(question, location_facts)
        if (answer_entities and question_entities
                and not (answer_entities & question_entities)):
            return False
        if claim_place and aliases:
            claim_place_normalized = _normalised_phrase(claim_place)
            if not any(re.search(r"(?:^|\s)%s(?:\s|$)" % re.escape(alias),
                                 claim_place_normalized) for alias in aliases):
                return False
        mentions_location = any(
            re.search(r"(?:^|\s)%s(?:\s|$)" % re.escape(alias),
                      _normalised_phrase(text))
            for alias in aliases | {_normalised_phrase(place)})
        requested = _normalised_phrase(place)
        requested_words = _content_tokens(place)
        evidence_matches_request = any(
            requested == alias
            or bool(requested_words and requested_words.issubset(_content_tokens(alias)))
            for alias in aliases)
        scope_ok = ("get_location_traffic" in names
                    and bool(re.search(r"\b(?:traffic|congestion|speed|conditions?|heavy|"
                                       r"moderate|free[- ]flow|jam|incidents?|accidents?|"
                                       r"closures?|hazards?)\b",
                                       text or "", re.IGNORECASE)))
        if aliases:
            return scope_ok and evidence_matches_request and (
                mentions_location or bool(_content_tokens(text) & _content_tokens(question)))
        return scope_ok and bool(requested and requested in _normalised_phrase(text))

    pure_limitation = bool(_HEDGE_RE.search(text or "")
                          and not _contains_specific_live_claim(text))
    if pure_limitation:
        limitation_sources = {
            "system": {"get_system_status"},
            "journey": _JOURNEY_EVIDENCE_TOOLS,
            "incidents": ({"get_journey", "get_journeys", "get_incidents"}
                          if _route_specific_incident_question(question)
                          else {"get_incidents"}),
            "congestion": {"get_congestion_summary", "get_location_traffic",
                           "get_traffic_forecast", "get_areas_to_avoid"},
            "alternatives": {"get_route_recommendations"},
        }.get(_intent_for_turn(question, context), set())
        if any(result.get("tool") in limitation_sources
               and (not result.get("ok", True)
                    or result.get("availability") in ("missing", "stale", "unavailable"))
               for result in results or []):
            return True
        return _question_relevance_matches(text, question, results, facts, context)
    detected_intent = detect_intent(question)
    if _route_specific_incident_question(question) and detected_intent == "incidents":
        intent = "incidents"
    elif _journey_scoped_question(question, context):
        intent = "journey"
    else:
        intent = _intent_for_turn(question, context)
    if intent == "system":
        scope_ok = ("get_system_status" in names
                    and bool(_SYSTEM_STATUS_CLAIM_RE.search(text or "")))
        return scope_ok and _question_relevance_matches(
            text, question, results, facts, context)
    if intent == "journey":
        journey_answer = bool(re.search(
            r"\b(?:journey|trip|eta|arrival|arrive|progress|delay|remaining|left|"
            r"minutes?|mins?)\b", text or "", re.IGNORECASE))
        scope_ok = bool(names & _JOURNEY_EVIDENCE_TOOLS) and journey_answer
        return scope_ok and _question_relevance_matches(
            text, question, results, facts, context)
    if intent == "incidents":
        if _route_specific_incident_question(question):
            scope_ok = bool(names & _JOURNEY_EVIDENCE_TOOLS) and bool(
                _ROUTE_INCIDENT_CLAIM_RE.search(text or ""))
        else:
            local_scope = bool(re.search(
                r"\b(?:near|around|within|area|junction|road|street)\b",
                question or "", re.IGNORECASE))
            question_entities = _entity_labels_in_text(question, facts)
            answer_entities = _entity_labels_in_text(text, facts)
            local_claim = ("get_location_traffic" in names and local_scope
                           and bool(question_entities & answer_entities)
                           and bool(_CITY_INCIDENT_CLAIM_RE.search(text or "")))
            scope_ok = (("get_incidents" in names
                         and bool(_CITY_INCIDENT_CLAIM_RE.search(text or "")))
                        or local_claim)
        return scope_ok and _question_relevance_matches(
            text, question, results, facts, context)
    if intent == "congestion":
        scope_ok = bool(names & {
            "get_congestion_summary", "get_location_traffic", "get_traffic_forecast",
            "get_areas_to_avoid",
        })
        return scope_ok and _question_relevance_matches(
            text, question, results, facts, context)
    return _question_relevance_matches(text, question, results, facts, context)


def _has_unsupported_claim(text, results, question=None, reason_sink=None,
                           selected_journey_id=None, context=None):
    """True when ``text`` makes a claim the turn's evidence does not support, or ignores the question.

    ``question`` is optional so callers that only have the answer (and the tests written before
    relevance existed) keep working; when it is supplied, a content-free non-answer to a real
    live-data question is rejected as irrelevant as well as a fabricated figure being rejected as
    inaccurate.

    ``reason_sink`` is an optional list; the rejection category is appended to it so a caller can
    record *why* grounding failed in one structured diagnostic line. It never changes the return
    value or the log output.
    """
    def reject(reason, facts=()):
        source_names = sorted({
            str(result.get("tool") or "unknown") for result in results
            if result.get("tool") in _SOURCE_TOOLS
        })
        LOG.info("Grounding rejected provider response: reason=%s tools=%s",
                 reason, source_names)
        if reason_sink is not None:
            reason_sink.append(reason)
        if facts:
            # Structured diagnostics: which unit+scope buckets the evidence covered (no values, so
            # nothing sensitive is logged) -- enough to see why relevance failed without the text.
            LOG.info("Grounding fact scope: reason=%s metrics=%s",
                     reason, sorted({str(fact.metric) for fact in facts}))
        return True

    if selected_journey_id is None:
        selected_journey_id = _selected_journey_id(context)
    source_results = [result for result in results if result.get("tool") in _SOURCE_TOOLS]
    if not source_results:
        if _contains_specific_live_claim(text):
            return reject("live_claim_without_source")
        if (question is not None
                and not _answer_uses_question_scope(text, question, [], facts=[], context=context)):
            return reject("answer_does_not_address_question")
        return False
    available_results = [
        result for result in source_results
        if result.get("ok", True)
        and result.get("availability") not in ("missing", "stale", "unavailable")
    ]
    if not available_results:
        if _contains_specific_live_claim(text):
            return reject("live_claim_without_available_source")
        if (question is not None and not _answer_uses_question_scope(
                text, question, source_results, facts=[], context=context)):
            return reject("answer_does_not_address_question")
        return False
    (evidence, numbers, typed_numbers, journey_ids, statuses, has_recommendation,
     has_journey_result, facts) = \
        _result_evidence(available_results)
    journey_records = _journey_records(available_results)
    journey_scoped = _journey_scoped_question(question, context)
    if journey_scoped:
        target_id = selected_journey_id
        requested = JOURNEY_ID_RE.search(question or "")
        if requested:
            target_id = requested.group(1)
        if target_id:
            journey_records = [item for item in journey_records
                               if str(item.get("journey_id") or "") == str(target_id)]
        elif len({str(item.get("journey_id")) for item in journey_records
                  if item.get("journey_id")}) != 1:
            journey_records = []
        statuses = {str(item.get("journey_state") or "").lower()
                    for item in journey_records if item.get("journey_state")}
        journey_ids = {str(item.get("journey_id")) for item in journey_records
                       if item.get("journey_id")}
        has_journey_result = bool(journey_records) or any(
            result.get("tool") in _JOURNEY_EVIDENCE_TOOLS for result in source_results)
    if (_CITY_INCIDENT_CLAIM_RE.search(text)
            and not _ROUTE_INCIDENT_CLAIM_RE.search(text)
            and not _local_incident_claim_supported(
                text, question, facts, context)
            and _unsupported_city_incident_claim(text, available_results)):
        return reject("unsupported_city_incident_claim")
    if (_SYSTEM_STATUS_CLAIM_RE.search(text)
            and _unsupported_system_status_claim(text, available_results)):
        return reject("unsupported_system_status_claim")
    if _FASTEST_CLAIM_RE.search(text) and not _fastest_route_supported(available_results):
        return reject("unsupported_fastest_route_claim")
    journey_id_matches = list(JOURNEY_ID_RE.finditer(text))
    if any(match.group(1) not in journey_ids for match in journey_id_matches):
        return reject("unknown_journey_id")
    journey_id_spans = [match.span() for match in journey_id_matches]
    for match in _NUMBER_RE.finditer(text):
        if any(start <= match.start() and match.end() <= end
               for start, end in journey_id_spans):
            continue
        try:
            value = float(match.group(0).rstrip("%"))
        except ValueError:
            continue
        if not any(_numbers_match(value, supported) for supported in numbers):
            return reject("unsupported_numeric_value")
        sentence = _claim_sentence(text, match.start(), match.end())
        metric = _numeric_metric(text, match.start(), match.end(), question, facts, context)
        if metric and not _metric_facts_support(
                value, metric, facts, question, selected_journey_id, sentence, context):
            return reject("numeric_value_mismatched_metric_%s" % metric)
        if (not metric and not _untyped_facts_support(
                value, facts, question, selected_journey_id, sentence, context)):
            return reject("numeric_value_mismatched_entity")
    for word, value in _NUMBER_WORDS.items():
        match = re.search(r"\b%s\b" % word, text, re.IGNORECASE)
        if match:
            if not any(_numbers_match(value, supported) for supported in numbers):
                return reject("unsupported_number_word")
            metric = _numeric_metric(text, match.start(), match.end(), question, facts, context)
            if metric and not _metric_facts_support(
                    value, metric, facts, question, selected_journey_id,
                    _claim_sentence(text, match.start(), match.end()), context):
                return reject("number_word_mismatched_metric_%s" % metric)
            if (not metric and not _untyped_facts_support(
                    value, facts, question, selected_journey_id,
                    _claim_sentence(text, match.start(), match.end()), context)):
                return reject("number_word_mismatched_entity")
    if _ALTERNATIVE_CLAIM_RE.search(text) and not has_recommendation:
        return reject("alternative_claim_without_recommendation")
    for match in _ROUTE_NAME_RE.finditer(text):
        if match.group(1).lower() not in evidence:
            return reject("unsupported_route_name")
    if has_journey_result:
        if (_has_positive_claim(text, ("active", "ongoing"))
                and "active" not in statuses):
            return reject("unsupported_active_journey_status")
        if (_has_positive_claim(text, ("completed", "complete", "arrived", "finished"))
                and "completed" not in statuses):
            return reject("unsupported_completed_journey_status")
        if _has_positive_claim(text, ("expired",)) and "expired" not in statuses:
            return reject("unsupported_expired_journey_status")
    if journey_scoped and _JOURNEY_REFERENCE_RE.search(text):
        answer_route = _journey_route_pair(text)
        if answer_route:
            target_id = selected_journey_id
            requested = JOURNEY_ID_RE.search(question or "")
            if requested:
                target_id = requested.group(1)
            matching = [item for item in journey_records
                        if not target_id or str(item.get("journey_id") or "") == str(target_id)]
            if len(matching) != 1:
                return reject("journey_identity_unverified")
            origin = _journey_endpoint(matching[0], "origin")
            destination = _journey_endpoint(matching[0], "destination")
            if not origin or not destination:
                return reject("journey_identity_unverified")
            normalize = lambda value: re.sub(r"\s+", " ", value).strip(" .,!").casefold()
            if (normalize(answer_route[0]) != normalize(origin)
                    or normalize(answer_route[1]) != normalize(destination)):
                return reject("journey_identity_mismatch")
    for term in ("heavy", "moderate", "free-flow", "congested", "blocked", "accident",
                 "slowdown", "slow", "smooth"):
        if re.search(r"\b%s\b" % re.escape(term), text, re.IGNORECASE) and term not in evidence:
            return reject("unsupported_traffic_condition")
    if _ROUTE_INCIDENT_CLAIM_RE.search(text) and _unsupported_route_incident_claim(
            text, available_results):
        return reject("unsupported_route_incident_claim")
    # A route question answered with a journey-status statement (or anything that never touches the
    # planned route) is relevant-proof positive but off-topic: it must fail grounding anyway.
    if (question is not None
            and route_arguments(question)
            and any(result.get("tool") == "plan_route" for result in available_results)
            and _JOURNEY_SCOPE_ANSWER_RE.search(text)
            and not _route_evidence_used(text, available_results)):
        return reject("answer_does_not_address_question", facts)
    if question is not None and _is_generic_non_answer(text, source_results, question):
        return reject("answer_does_not_address_question", facts)
    if not _answer_uses_question_scope(text, question, available_results, facts, context):
        return reject("answer_does_not_address_question", facts)
    return False


def _claims_current_source_data(text, tool):
    if tool == "get_incidents":
        return bool(_CITY_INCIDENT_CLAIM_RE.search(text)
                    and not _ROUTE_INCIDENT_CLAIM_RE.search(text))
    if tool in ("get_journey", "get_journeys"):
        return bool(
            _ROUTE_INCIDENT_CLAIM_RE.search(text)
            or _FASTEST_CLAIM_RE.search(text)
            or JOURNEY_ID_RE.search(text)
            or _NUMBER_RE.search(text)
            or any(_has_positive_claim(text, (term,)) for term in
                   ("active", "ongoing", "completed", "complete", "arrived", "finished",
                    "expired"))
        )
    if tool == "get_route_recommendations":
        return bool(_ALTERNATIVE_CLAIM_RE.search(text) or _FASTEST_CLAIM_RE.search(text))
    if tool == "get_congestion_summary":
        return bool(
            _NUMBER_RE.search(text)
            or any(re.search(r"\b%s\b" % re.escape(term), text, re.IGNORECASE)
                   for term in ("heavy", "moderate", "free-flow", "congested", "blocked",
                                "slowdown", "slow", "smooth"))
        )
    if tool == "get_system_status":
        return bool(_SYSTEM_STATUS_CLAIM_RE.search(text))
    if tool in ("plan_route", "suggest_departure"):
        return bool(
            _NUMBER_RE.search(text)
            or _FASTEST_CLAIM_RE.search(text)
            or _ALTERNATIVE_CLAIM_RE.search(text)
            or _ROUTE_INCIDENT_CLAIM_RE.search(text)
            or re.search(r"\b(?:route|distance|eta|travel\s+time|drive)\b", text, re.IGNORECASE)
        )
    if tool == "get_location_traffic":
        return bool(
            _NUMBER_RE.search(text)
            or any(re.search(r"\b%s\b" % re.escape(term), text, re.IGNORECASE)
                   for term in ("heavy", "moderate", "free-flow", "congested", "blocked",
                                "slowdown", "slow", "smooth"))
        )
    if tool == "get_traffic_forecast":
        return bool(
            _NUMBER_RE.search(text)
            or re.search(r"\b(?:forecast|predicted|horizon)\b", text, re.IGNORECASE)
        )
    if tool == "get_areas_to_avoid":
        return bool(
            _NUMBER_RE.search(text)
            or any(re.search(r"\b%s\b" % re.escape(term), text, re.IGNORECASE)
                   for term in ("heavy", "congested", "blocked", "avoid", "slow"))
        )
    if tool == "start_journey_monitoring":
        return bool(re.search(r"\bmonitor(?:ing|ed)?\b", text, re.IGNORECASE))
    return False


def _fastest_route_supported(results):
    """True only when a route comparison in this turn actually identified a fastest route.

    A hold/no-switch journey decision, a single planned route, or an area/congestion summary never
    supports calling a route the fastest: only an on-demand plan that compared two or more routes
    for the same origin and destination does.
    """
    for result in results:
        if result.get("tool") not in ("plan_route", "suggest_departure"):
            continue
        if not result.get("ok", True):
            continue
        if result.get("availability") in ("missing", "stale", "unavailable"):
            continue
        data = result.get("data") or {}
        routes = [item for item in data.get("routes") or [] if isinstance(item, dict)]
        if len(routes) >= 2 and data.get("fastest_rank"):
            return True
        # The plan itself labelled a route the fastest -- its headline says so ("... by the fastest
        # route ...") and it ranked the candidates itself, so a model that repeats that wording is
        # echoing the source, not inventing a comparison. Rejecting the echo is a false positive.
        if routes and data.get("fastest_rank") and "fastest" in str(result.get("headline") or "").lower():
            return True
    return False


def _local_incident_claim_supported(text, question, facts, context=None):
    if (_CITYWIDE_SCOPE_RE.search(text or "")
            or _CITYWIDE_SCOPE_RE.search(question or "")):
        return False
    local_facts = [fact for fact in facts or []
                   if fact.metric in _LOCAL_INCIDENT_METRICS and fact.fresh]
    if not local_facts:
        return False
    labels = _entity_labels_in_text(text or "", local_facts)
    if not labels:
        labels = _entity_labels_in_text(question or "", local_facts)
    if not labels and context and _has_context_reference(question or "", context):
        labels = _entity_labels_in_text(
            " ".join(str(item) for item in context.get("places") or []), local_facts)
    explicit_scope = bool(
        re.search(r"\b(?:near|around|within|area|junction|road|street)\b",
                  "%s %s" % (text or "", question or ""), re.IGNORECASE)
        or location_argument(question or ""))
    if not labels:
        return explicit_scope and any(_NUMBER_RE.search(text or ""))
    matching = [fact for fact in local_facts if _fact_matches_labels(fact, labels)]
    if not matching:
        return explicit_scope and any(_NUMBER_RE.search(text or ""))
    if _NUMBER_RE.search(text or "") or any(
            re.search(r"\b%s\b" % word, text or "", re.IGNORECASE)
            for word in _NUMBER_WORDS):
        return True
    negative = bool(re.search(r"\b(?:no|none|zero|not\s+any|without)\b",
                              text or "", re.IGNORECASE))
    return any(fact.value == 0 for fact in matching) if negative else any(
        fact.value > 0 for fact in matching)


def _unsupported_city_incident_claim(text, results):
    incident_results = [
        result for result in results
        if result.get("tool") in ("get_incidents", "get_areas_to_avoid")
        and result.get("availability") in ("live", "empty")
    ]
    if not incident_results:
        return True
    data = incident_results[-1].get("data") or {}
    events = data.get("events") or data.get("incidents") or []
    total = data.get("event_count", data.get("incident_count"))
    active = data.get("active_count")
    severe = data.get("severe_incident_count")
    moderate = data.get("moderate_incident_count")
    if isinstance(events, list):
        severities = [
            str(event.get("severity") or "").casefold()
            for event in events if isinstance(event, dict)
        ]
        if not isinstance(severe, int):
            severe = sum(1 for value in severities
                         if value in ("high", "heavy", "severe", "critical"))
        if not isinstance(moderate, int):
            moderate = sum(1 for value in severities if value in ("moderate", "medium"))
        if total is None:
            total = len(events)
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        return True
    if not isinstance(active, int) or isinstance(active, bool) or active < 0:
        active = None
    if not isinstance(severe, int) or isinstance(severe, bool) or severe < 0:
        severe = None
    if not isinstance(moderate, int) or isinstance(moderate, bool) or moderate < 0:
        moderate = None
    negative = bool(re.search(
        r"\b(?:no|none|zero|not\s+any|without)\b.{0,55}\b"
        r"(?:incidents?|accidents?|jams?|closures?|hazards?|"
        r"congestion\s+event(?:s|\(s\))?)\b",
        text, re.IGNORECASE))
    if re.search(r"\b(?:severe|high[- ]severity|critical)\b", text, re.IGNORECASE):
        count = severe
    elif re.search(r"\bmoderate\b", text, re.IGNORECASE):
        count = moderate
    elif active is not None and re.search(r"\bactive\b", text, re.IGNORECASE):
        count = active
    else:
        count = total
    if count is None:
        return True
    positive = not negative
    return bool((negative and count > 0) or (positive and count == 0))


def _unsupported_system_status_claim(text, results):
    matches = [result for result in results if result.get("tool") == "get_system_status"]
    if not matches:
        return True
    data = matches[-1].get("data") or {}
    reachable = data.get("reachable")
    ready = data.get("ready")
    lowered = text.lower()
    if re.search(r"\b(?:healthy)\b", lowered):
        return True
    negative_reachability = bool(re.search(
        r"\b(?:not\s+running|not\s+reachable|down|unavailable)\b", lowered))
    positive_reachability = bool(re.search(r"\b(?:running|reachable|up)\b", lowered))
    if negative_reachability and reachable is True:
        return True
    if positive_reachability and reachable is False:
        return True
    negative_readiness = bool(re.search(r"\b(?:not\s+ready|no\s+forecast)\b", lowered))
    positive_readiness = bool(re.search(r"\bready\b", lowered) and not negative_readiness)
    if negative_readiness and ready is True:
        return True
    if positive_readiness and ready is False:
        return True
    if re.search(r"\bforecasts?\s+(?:are\s+)?available\b", lowered):
        horizons = data.get("horizons_min")
        if ready is not True or not horizons:
            return True
    return False


def _route_journeys(results):
    journeys = []
    snapshot_availability = None
    for result in results:
        if result.get("tool") not in (
                "get_journey", "get_journeys", "get_route_recommendations"):
            continue
        snapshot_availability = result.get("availability")
        data = result.get("data") or {}
        if isinstance(data.get("journey"), dict):
            journeys.append(data["journey"])
        journeys.extend(item for item in data.get("journeys") or [] if isinstance(item, dict))
        journeys.extend(item for item in data.get("decisions") or [] if isinstance(item, dict))
    return journeys, snapshot_availability


def _city_incident_events(results):
    events = []
    for result in results:
        if (result.get("tool") != "get_incidents"
                or result.get("availability") not in ("live", "empty")):
            continue
        events.extend(item for item in (result.get("data") or {}).get("events") or []
                      if isinstance(item, dict))
    return events


def _unsupported_route_incident_claim(text, results):
    journeys, _ = _route_journeys(results)
    possible_routes = [item for item in journeys if item.get("journey_state") == "active"]
    current = [item for item in journeys
               if item.get("journey_state") == "active" and not item.get("stale")
               and item.get("route_incident_state") == "current"
               and item.get("incidents_ahead") is not None]
    if not current:
        return True
    if len(possible_routes) > 1:
        identifiers = set(JOURNEY_ID_RE.findall(text))
        labels = {str(item.get("label") or "").lower() for item in possible_routes}
        if not identifiers and not any(label and label in text.lower() for label in labels):
            return True

    counts = [item["incidents_ahead"] for item in current]
    is_negative = bool(re.search(
        r"\b(?:no|not|none|zero|without)\b.{0,55}\b(?:incidents?|accidents?|"
        r"jams?|closures?|hazards?)\b", text, re.IGNORECASE))
    is_positive = bool(re.search(
        r"\b(?:incidents?|accidents?|jams?|closures?|hazards?)\b", text, re.IGNORECASE)
        and not is_negative)
    if is_negative and any(count > 0 for count in counts):
        return True
    if is_positive and all(count == 0 for count in counts):
        return True

    route_ids = {
        str(event_id)
        for item in current
        for event_id in item.get("incident_ids") or []
    }
    route_events = [event for event in _city_incident_events(results)
                    if str(event.get("event_id")) in route_ids]
    all_events = _city_incident_events(results)
    lowered = text.lower()
    for event in all_events:
        names = (event.get("area"), event.get("anchor_name"))
        if any(name and str(name).lower() in lowered for name in names):
            if str(event.get("event_id")) not in route_ids:
                return True
    mentioned_severities = {
        str(event.get("severity") or "").lower()
        for event in all_events
        if event.get("severity") and
        re.search(r"\b%s\b" % re.escape(str(event["severity"]).lower()),
                  text, re.IGNORECASE)
    }
    supported_severities = {
        str(event.get("severity") or "").lower() for event in route_events
        if event.get("severity")
    }
    return bool(mentioned_severities - supported_severities)


def _route_incident_fallback(results):
    # A freshly planned route carries its own route-scoped incidents; prefer that concrete answer
    # over the monitored-journey wording when the turn planned a route on demand.
    for plan in reversed([item for item in results
                          if item.get("tool") == "plan_route" and item.get("ok", True)
                          and item.get("availability") in ("live", "empty")]):
        data = plan.get("data") or {}
        origin = (data.get("origin") or {}).get("name")
        destination = (data.get("destination") or {}).get("name")
        label = ("%s to %s" % (origin, destination)) if origin and destination else "that route"
        count = data.get("incident_count")
        if isinstance(count, int) and not isinstance(count, bool):
            if count == 0:
                return ("No active congestion events are recorded on the route from %s right now. "
                        "That does not guarantee the road is clear." % label)
            incidents = [event for event in data.get("incidents") or [] if isinstance(event, dict)]
            locations = [str(event.get("area") or event.get("anchor_name")) for event in incidents
                         if event.get("area") or event.get("anchor_name")]
            detail = (" Reported near: %s." % ", ".join(locations[:3])) if locations else ""
            incident_word = "incident" if count == 1 else "incidents"
            return ("%d active congestion %s are recorded on the route from %s.%s"
                    % (count, incident_word, label, detail))
    journeys, availability = _route_journeys(results)
    current = [item for item in journeys
               if item.get("journey_state") == "active" and not item.get("stale")]
    possible_routes = [item for item in journeys if item.get("journey_state") == "active"]
    checked = [item for item in current
               if item.get("route_incident_state") == "current"
               and item.get("incidents_ahead") is not None]
    if len(possible_routes) > 1:
        return ("I found multiple active journeys, so I can't tell which route you mean. "
                "Which journey are you asking about?")
    if len(checked) > 1:
        return ("I found multiple active journeys, so I can't tell which route you mean. "
                "Which journey are you asking about?")
    if len(checked) == 1:
        journey = checked[0]
        count = int(journey["incidents_ahead"])
        label = journey.get("label") or journey.get("journey_id") or "your journey"
        if count == 0:
            return ("The latest Journey Intelligence check for %s reports no active incidents "
                    "ahead. That does not guarantee the road is completely safe."
                    % label)
        route_ids = {str(value) for value in journey.get("incident_ids") or []}
        matching = [event for event in _city_incident_events(results)
                    if str(event.get("event_id")) in route_ids]
        locations = [
            "%s%s" % (event.get("area") or event.get("anchor_name"),
                      " (%s)" % event["severity"] if event.get("severity") else "")
            for event in matching if event.get("area") or event.get("anchor_name")
        ]
        detail = (" Matching city-wide records: %s." % ", ".join(locations)
                  if locations else "")
        incident_word = "incident" if count == 1 else "incidents"
        return ("The latest Journey Intelligence check reports %s active %s ahead for %s.%s"
                % (count, incident_word, label, detail))
    if any(item.get("route_incident_state") == "stale" for item in journeys):
        return "The route-incident decision is stale, so I can't confirm current incidents ahead."
    if journeys and all(item.get("journey_state") == "completed" for item in journeys):
        return "That journey is completed; there is no current route-incident check for it."
    if availability == "missing":
        return "Journey data has not been published yet, so I can't confirm incidents ahead."
    if availability == "unavailable":
        return "Journey data is unavailable, so I can't confirm incidents ahead."
    if availability == "empty":
        return "No journey is being watched, so there is no current route to check for incidents."
    if not journeys:
        return "City-wide incident data does not establish whether an incident is on your route."
    if any(item.get("route_incident_state") == "not_checked" for item in journeys):
        return "The current journey data has no route-incident check, so I can't confirm incidents ahead."
    if any(item.get("route_incident_state") == "unavailable" for item in journeys):
        return "The route-incident data is incomplete, so I can't confirm incidents ahead."
    return None


def _alternative_check_failed(journey):
    """True when Journey Intelligence recorded that its alternative-route search did not complete.

    Prefers the structured ``alternative_state`` the journey tool publishes; falls back to the raw
    ``find_alternatives`` trace for a journey that carries only its evaluation. A search that ran,
    or was deliberately skipped, is a real "no alternative" outcome; a FAILED search means the
    alternatives could not be evaluated, so the agent must say it cannot confirm.
    """
    state = journey.get("alternative_state")
    if state is not None:
        return state == "unavailable"
    evaluation = journey.get("evaluation") or []
    if not isinstance(evaluation, list):
        return False
    for entry in evaluation:
        if not isinstance(entry, dict) or entry.get("tool") != "find_alternatives":
            continue
        if not entry.get("skipped") and not entry.get("ok", True):
            return True
    return False


def _alternative_route_fallback(results):
    """A grounded answer for an alternative-route question when the model's claim is unsupported.

    It keeps two outcomes apart: a fresh decision that recommends no alternative ("nothing usable
    was found") versus data that is stale, missing, or could not be evaluated ("I can't confirm").
    Collapsing the two into a single sentence is what made the assistant sound as though it had
    checked when it had not.
    """
    # A freshly planned route carries its own route count; prefer that concrete answer.
    for plan in reversed([item for item in results
                          if item.get("tool") == "plan_route" and item.get("ok", True)
                          and item.get("availability") in ("live", "empty")]):
        data = plan.get("data") or {}
        origin = (data.get("origin") or {}).get("name")
        destination = (data.get("destination") or {}).get("name")
        label = ("%s to %s" % (origin, destination)) if origin and destination else "that route"
        count = data.get("route_count")
        if isinstance(count, int) and not isinstance(count, bool):
            if count <= 1:
                return ("I planned %s and only one usable route came back, so there is no "
                        "alternative route to compare right now." % label)
            return ("I planned %s and found %d route(s); the fastest is the one to take. I can't "
                    "confirm a quicker alternative from this data." % (label, count))
    journeys, availability = _route_journeys(results)
    known_ids = {str(item.get("journey_id")) for item in journeys if item.get("journey_id")}
    if len(known_ids) > 1:
        return ("I found multiple journeys, so I can't tell which one you mean. Which journey are "
                "you asking about?")
    recommended = [item for item in journeys if isinstance(item.get("alternative"), dict)]
    if recommended:
        item = recommended[0]
        label = item.get("label") or item.get("journey_id") or "your journey"
        gain = (item["alternative"] or {}).get("gain_min")
        if isinstance(gain, (int, float)) and not isinstance(gain, bool):
            return ("A faster route is recommended for %s and saves about %s minutes."
                    % (label, ("%s" % round(float(gain), 1))))
        return "A faster route is recommended for %s." % label
    active = [item for item in journeys
              if item.get("journey_state") == "active" and not item.get("stale")]
    if active:
        journey = active[0]
        label = journey.get("label") or journey.get("journey_id") or "your journey"
        if _alternative_check_failed(journey):
            return ("The latest Journey Intelligence check for %s could not evaluate alternative "
                    "routes, so I can't confirm whether a faster route exists." % label)
        return ("The latest Journey Intelligence check for %s is not recommending an alternative "
                "route right now." % label)
    if any(item.get("journey_state") == "active" and item.get("stale") for item in journeys):
        return ("The latest route decision is stale, so I can't confirm whether a faster route is "
                "available right now.")
    if journeys and all(item.get("journey_state") == "completed" for item in journeys):
        return "That journey is completed; there is no current route recommendation for it."
    if availability == "missing":
        return ("Journey data has not been published yet, so I can't check for an alternative "
                "route.")
    if availability == "unavailable":
        return ("Journey data is unavailable right now, so I can't check for an alternative route.")
    if availability == "empty":
        return ("You're not watching a journey, so there is nothing to compare an alternative route "
                "against.")
    return None


@dataclass(frozen=True)
class ToolInvocation:
    """A record of one tool call this turn made, kept for the caller and for tests."""

    name: str
    arguments: Dict[str, Any]
    ok: bool
    availability: str
    headline: str

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "arguments": dict(self.arguments), "ok": self.ok,
                "availability": self.availability, "headline": self.headline}


@dataclass(frozen=True)
class AgentReply:
    """The result of one turn: the text to show, plus how it was produced.

    ``session_id`` is None for a stateless turn and the conversation id otherwise, so a caller that
    knows nothing about memory keeps working unchanged.
    """

    text: str
    provider: str
    tool_calls: List[ToolInvocation] = field(default_factory=list)
    steps: int = 0
    error: Optional[str] = None
    session_id: Optional[str] = None
    error_code: Optional[str] = None
    error_kind: Optional[str] = None
    request_id: Optional[str] = None
    request_shape: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "provider": self.provider, "steps": self.steps,
                "error": self.error, "ok": self.ok, "session_id": self.session_id,
                "tool_calls": [call.as_dict() for call in self.tool_calls]}


class InteractionAgent:
    """Orchestrates a provider, its tools, the published traffic data and (optionally) memory.

    Everything is injectable so tests run with a stub provider, a stub registry and a temporary
    database, and need no AWS, no Kafka and no files.
    """

    name = "interaction"

    def __init__(self, config: Optional[InteractionConfig] = None, provider=None, registry=None,
                 system_prompt: Optional[str] = None, memory: Optional[ConversationMemory] = None):
        self.config = config or InteractionConfig.from_env()
        self.provider = provider or build_llm_provider(self.config)
        self.registry = registry or build_default_registry()
        self.system_prompt = system_prompt or build_system_prompt()
        # Constructing memory opens nothing; the database is only touched once a session is used.
        self.memory = memory if memory is not None else ConversationMemory.from_config(self.config)

    # -- sessions --------------------------------------------------------------
    def new_session(self, context=None) -> Optional[str]:
        """Start a new conversation. Returns None when memory is switched off."""
        if not self.memory.enabled:
            return None
        return self.memory.create_session(context=context)

    # -- one turn --------------------------------------------------------------
    def answer(self, message: str, session_id: Optional[str] = None,
               journey_id: Optional[str] = None) -> AgentReply:
        """Answer one user message. Never raises; failures come back as an :class:`AgentReply`.

        Without ``session_id`` this is a stateless single turn. With one, the turn is part of a
        conversation: prior messages are replayed as context, this turn is stored, and the same
        ``session_id`` comes back on the reply.

        ``journey_id`` is the journey the traveller has selected on the dashboard. It is carried as
        context -- not as evidence -- so the agent treats "my journey" as that journey. An origin
        and destination named in the message, or a journey id typed in the message, always takes
        priority over the selection.
        """
        text = (message or "").strip()
        if not text:
            return AgentReply(text=EMPTY_QUESTION_REPLY, provider=self.provider.name,
                              session_id=session_id)
        started = time.perf_counter()
        last_response: Any = None

        session = session_id or None
        use_memory = bool(session) and self.memory.enabled
        history: List[Dict[str, str]] = []
        context: Dict[str, Any] = {}
        if use_memory:
            session = self.memory.ensure_session(session)
            history = [{"role": item["role"],
                        "content": strip_thinking_tags(item.get("content", ""))}
                       for item in self.memory.history(session)[-2:]]
            context = dict(self.memory.get_context(session) or {})
            self.memory.add_message(session, "user", text)
        # The dashboard selection is this turn's context. It is expressed as a distinct key so a
        # provider can tell "the journey the traveller is looking at" from a journey merely
        # mentioned earlier. Passing it also keeps a session-less turn resolvable.
        if journey_id:
            context["selected_journey_id"] = str(journey_id)
        history = _history_for_question(history, text, context)
        context_arg = _provider_context(text, context)

        messages: List[Dict[str, Any]] = list(history) + [{"role": "user", "content": text}]
        base_messages = list(messages)
        tool_specs = self.registry.specs()
        invocations: List[ToolInvocation] = []
        results: List[Dict[str, Any]] = []
        preferred_tools: List[str] = []

        # A route enquiry the traveller is part-way through ("...to BMS College" -> "Banashankari")
        # continues with the endpoint they just supplied, ahead of any dashboard selection, so the
        # reply finishes the route they asked about instead of reporting the selected journey.
        clarification = _clarification_call(text, context, self.registry)
        if clarification:
            required_calls = [clarification]
        elif isinstance(self.provider, BedrockConverseProvider):
            # The model selects its own tools semantically; the only evidence offered up front is a
            # fresh read of the journey the traveller has actually selected.
            required_calls = [call for call in (_selected_journey_seed(text, context),) if call]
        else:
            required_calls = _required_tool_calls(text, context)
        if required_calls:
            preferred_tools.append(required_calls[0][0])
        for name, arguments in required_calls:
            call_id = "required-" + name
            result = self.registry.call(name, arguments)
            results.append(result)
            invocations.append(ToolInvocation(
                name=name, arguments=dict(arguments), ok=bool(result.get("ok", True)),
                availability=str(result.get("availability") or ""),
                headline=str(result.get("headline") or "")))
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [{"id": call_id, "name": name,
                                             "arguments": dict(arguments)}]})
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "name": name, "result": _compact_for_prompt(result)})

        final_text: Optional[str] = None
        error: Optional[str] = None
        step = 0
        # ``budget`` bounds the rounds that fetch evidence (each tool-call round); ``step`` counts
        # every model turn and is what the reply reports. Keeping them apart lets a corrective
        # retry re-word an answer without eating into the budget that real orchestration needs.
        budget = 0
        ground_retries = 0
        grounding_reasons: List[str] = []
        fallback_activated = False
        retry_tool_requested = False
        retry_tools_allowed = False
        retry_prompt_index = None
        rejected_draft = ""
        usage_calls: List[Optional[Dict[str, Any]]] = []
        provider_calls: List[Dict[str, Any]] = []
        while budget < MAX_STEPS:
            step += 1
            retry_mode = ground_retries > 0
            has_tool_exchange = any(
                item.get("role") == "assistant" and item.get("tool_calls")
                for item in messages)
            tool_config_available = (not retry_mode or retry_tools_allowed
                                     or has_tool_exchange)
            response = self._converse(
                messages, tool_specs if tool_config_available else [], context_arg)
            usage = getattr(response, "usage", None)
            usage_calls.append(dict(usage) if isinstance(usage, dict) else None)
            call_diagnostics = {
                "request_shape": getattr(response, "request_shape", None),
                "usage_available": isinstance(usage, dict),
            }
            if isinstance(response, AgentReply):                 # provider failed, already shaped
                final_text, error = response.text, response.error
                last_response = None
                call_diagnostics.update({
                    "error_code": response.error_code,
                    "error_kind": response.error_kind,
                    "request_id": response.request_id,
                })
                provider_calls.append(call_diagnostics)
                break
            provider_calls.append(call_diagnostics)
            last_response = response
            if retry_mode and response.wants_tools and not retry_tools_allowed:
                retry_tool_requested = True
                final_text = NO_ANSWER_REPLY
                break
            if not response.wants_tools:
                candidate = (response.text or "").strip() or NO_ANSWER_REPLY
                if (isinstance(self.provider, BedrockConverseProvider)
                        and ground_retries < GROUNDING_RETRY_LIMIT
                        and candidate not in (NO_ANSWER_REPLY, STEP_LIMIT_REPLY)
                        and _has_unsupported_claim(candidate, results, question=text,
                                                   selected_journey_id=_selected_journey_id(context),
                                                   reason_sink=grounding_reasons,
                                                   context=context_arg)):
                    ground_retries += 1
                    retry_evidence = _retry_results_for_question(
                        text, results, context_arg, invocations)
                    retry_tools_allowed = not any(
                        result.get("availability") in ("live", "empty")
                        and result.get("ok", True) for result in retry_evidence)
                    messages = list(base_messages)
                    if messages and messages[-1].get("role") == "user":
                        messages[-1] = {
                            "role": "user",
                            "content": _grounding_retry_prompt(
                                text, strip_thinking_tags(candidate), grounding_reasons,
                                retry_evidence, context_arg, retry_tools_allowed),
                        }
                    else:
                        messages.append({
                            "role": "user",
                            "content": _grounding_retry_prompt(
                                text, strip_thinking_tags(candidate), grounding_reasons,
                                retry_evidence, context_arg, retry_tools_allowed),
                        })
                    retry_prompt_index = len(messages) - 1
                    rejected_draft = strip_thinking_tags(candidate)
                    continue
                final_text = candidate
                break
            budget += 1
            response_calls = list(response.tool_calls)
            if retry_mode:
                retry_tools_allowed = False
            for call in response_calls:
                if call.name not in preferred_tools:
                    preferred_tools.append(call.name)
            if (isinstance(self.provider, BedrockConverseProvider)
                    and any(call.name == "get_incidents" for call in response_calls)
                    and _route_specific_incident_question(text)
                    and not any(call.name == "get_journeys" for call in response_calls)
                    and not any(call.name == "get_journey" for call in response_calls)
                    and not any(result.get("tool") in ("get_journey", "get_journeys")
                                for result in results)):
                selected = _selected_journey_id(context)
                response_calls.append(ToolCall(
                    name="get_journey" if selected else "get_journeys",
                    arguments={"journey_id": selected} if selected else {},
                    id=("related-get_journey-%d" if selected else
                        "related-get_journeys-%d") % step))
            messages.append({"role": "assistant", "content": response.text or "",
                             "tool_calls": [{"id": call.id, "name": call.name,
                                             "arguments": dict(call.arguments)}
                                            for call in response_calls]})
            for call in response_calls:
                cached = next((previous for previous, invocation in zip(
                    reversed(results), reversed(invocations))
                    if invocation.name == call.name
                    and invocation.arguments == dict(call.arguments)
                    and invocation.ok
                    and invocation.availability in ("live", "empty")), None)
                if cached is None:
                    result = self.registry.call(call.name, call.arguments)
                    results.append(result)
                    invocations.append(ToolInvocation(
                        name=call.name, arguments=dict(call.arguments),
                        ok=bool(result.get("ok", True)),
                        availability=str(result.get("availability") or ""),
                        headline=str(result.get("headline") or "")))
                    prompt_result = _compact_for_prompt(result)
                else:
                    result = cached
                    prompt_result = {
                        "tool": call.name,
                        "availability": cached.get("availability"),
                        "duplicate_result": True,
                        "headline": "The identical result was already provided earlier this turn.",
                    }
                messages.append({"role": "tool", "tool_call_id": call.id or call.name,
                                 "name": call.name, "result": prompt_result})
            if retry_mode and response_calls and retry_prompt_index is not None:
                refreshed_evidence = _retry_results_for_question(
                    text, results, context_arg, invocations)
                messages[retry_prompt_index]["content"] = _grounding_retry_prompt(
                    text, rejected_draft, grounding_reasons, refreshed_evidence,
                    context_arg, allow_tool_calls=False)
        if final_text is None:
            final_text = STEP_LIMIT_REPLY
        final_text = strip_thinking_tags(final_text) or NO_ANSWER_REPLY
        fallback_tools = _fallback_tools_for_question(text, preferred_tools, context_arg)
        fallback_supported = False
        usable_fallback_evidence = any(
            result.get("tool") in fallback_tools and result.get("ok", True)
            and result.get("availability") in ("live", "empty")
            for result in results)
        should_fallback = bool(
            retry_tool_requested
            or (error is None and final_text not in (NO_ANSWER_REPLY, STEP_LIMIT_REPLY)
                and _has_unsupported_claim(
                    final_text, results, question=text,
                    selected_journey_id=_selected_journey_id(context),
                    reason_sink=grounding_reasons, context=context_arg))
            or (error is not None and usable_fallback_evidence))
        if should_fallback:
            fallback_activated = True
            LOG.info("Using grounded fallback: selected_tools=%s result_tools=%s",
                     preferred_tools,
                     sorted({str(result.get("tool") or "unknown") for result in results}))
            fallback_results = results
            if error is not None:
                fallback_results = [
                    result for result in results
                    if result.get("tool") in fallback_tools and result.get("ok", True)
                    and result.get("availability") in ("live", "empty")
                ]
            if route_arguments(text):
                final_text = _tool_fallback(fallback_results, ["plan_route"], question=text,
                                            context=context_arg)
            elif location_argument(text):
                final_text = _tool_fallback(fallback_results, ["get_location_traffic"], question=text,
                                            context=context_arg)
            elif _ALTERNATIVE_CLAIM_RE.search(final_text):
                final_text = (_alternative_route_fallback(fallback_results)
                              or _tool_fallback(fallback_results, fallback_tools, question=text,
                                                context=context_arg)
                              if fallback_results else
                              "I can't confirm alternative routes without current journey data.")
            elif _ROUTE_INCIDENT_CLAIM_RE.search(final_text):
                final_text = (_route_incident_fallback(fallback_results)
                              or _tool_fallback(fallback_results, fallback_tools, question=text,
                                                context=context_arg)
                              if fallback_results else
                              "I can't confirm route incidents without current journey data.")
            else:
                final_text = (_tool_fallback(fallback_results, fallback_tools, question=text,
                                             context=context_arg)
                              if fallback_results else NO_ANSWER_REPLY)
            fallback_supported = _fallback_response_supported(
                final_text, text, fallback_results, context_arg, fallback_tools)
            if not fallback_supported:
                final_text = _QUESTION_LIMITATION_FALLBACK

        if use_memory:
            # Whether this reply actually answered the question. A grounded fallback is still a
            # data-backed answer; only the non-answers (no data, step limit, provider failure) are
            # flagged so a later turn is told the previous message was not an answer.
            grounded = (
                final_text not in (NO_ANSWER_REPLY, STEP_LIMIT_REPLY, PROVIDER_ERROR_REPLY)
                and (error is None or fallback_supported))
            requested_selection = str(journey_id) if journey_id else _selected_journey_id(context)
            self._persist(session, text, final_text, invocations, results,
                          selection=_selection_to_carry(requested_selection, results),
                          grounded=grounded)

        _log_turn(
            session=session, provider=self.provider.name,
            selected_journey=(str(journey_id) if journey_id else _selected_journey_id(context)),
            chosen_tools=preferred_tools, invocations=invocations,
            steps=step, retries=ground_retries, fallback=fallback_activated,
            grounding_reasons=grounding_reasons, error=error, response=last_response,
            usage_calls=usage_calls, provider_calls=provider_calls,
            explicit_route=bool(route_arguments(text)),
            duration_ms=int((time.perf_counter() - started) * 1000),
            data_results=results)

        return AgentReply(text=final_text, provider=self.provider.name, tool_calls=invocations,
                          steps=step, error=error, session_id=session)

    # -- internals -------------------------------------------------------------
    def _converse(self, messages, tool_specs, context):
        """Call the provider. On failure return a ready-made reply instead of raising."""
        try:
            if context is None:                                  # stateless: Phase 1 call shape
                return self.provider.converse(messages, tool_specs, system=self.system_prompt)
            return self.provider.converse(messages, tool_specs, system=self.system_prompt,
                                          context=context)
        except Exception as exc:                                 # a bad provider must not 500 the turn
            error_kind = getattr(exc, "failure_kind", "provider_error")
            error_code = getattr(exc, "error_code", None)
            LOG.warning("interaction agent provider %r failed: kind=%s code=%s",
                        self.provider.name, error_kind, error_code)
            return AgentReply(text=PROVIDER_ERROR_REPLY, provider=self.provider.name,
                              error=str(exc) or "provider request failed",
                              error_code=error_code, error_kind=error_kind,
                              request_id=getattr(exc, "request_id", None),
                              request_shape=getattr(exc, "request_shape", None))

    def _persist(self, session, question, answer_text, invocations, results,
                 selection=None, grounded=True):
        """Store the turn. A memory failure must never lose the answer the traveller already has.

        Context carried forward is limited to what a tool actually reported (topic, journey ids,
        places) plus the dashboard selection and whether the reply was data-backed. The selection is
        rewritten every turn -- set when still valid, dropped once its journey finishes -- so a
        follow-up keeps the traveller's journey without ever resurrecting a completed one.
        """
        try:
            self.memory.add_message(session, "assistant", answer_text,
                                    tool_calls=[call.as_dict() for call in invocations] or None)
            changes = context_update(question, invocations, results)
            changes["last_answer_grounded"] = bool(grounded)
            remove = []
            if selection:
                changes["selected_journey_id"] = selection
            else:
                remove.append("selected_journey_id")
            # An unfinished route enquiry is remembered across turns so the traveller's next message
            # can supply the missing endpoint; it is forgotten once the route resolves or the
            # traveller moves on to a new topic.
            pending_action, pending_value = _pending_route_update(question, invocations, results)
            if pending_action == "set":
                changes["pending_route"] = pending_value
            elif pending_action == "clear":
                remove.append("pending_route")
            self.memory.update_context(session, remove=tuple(remove), **changes)
        except Exception as exc:                                 # noqa: BLE001 - memory is optional
            LOG.warning("could not persist interaction turn for %s: %s", session, exc)

    def tool_names(self) -> List[str]:
        """The read-only tools this agent may use, in registration order."""
        return self.registry.names()


def context_update(question, invocations, results) -> Dict[str, Any]:
    """The context to carry forward from a turn: topic, journey ids and places.

    Pulled only from tool results and the question itself, so nothing is remembered that a tool did
    not actually report.
    """
    changes: Dict[str, Any] = {}
    intents = []
    for invocation in invocations:
        intent = TOOL_INTENT.get(invocation.name)
        if intent and intent not in intents:
            intents.append(intent)
    primary_intent = detect_intent(question)
    if primary_intent:
        changes["last_intent"] = primary_intent
    elif intents:
        changes["last_intent"] = intents[0]

    journey_ids = []
    places: List[str] = []
    for result in results:
        data = result.get("data") or {}
        journey_ids.extend(_journey_ids_from(data))
        places.extend(_places_from(data))
    if journey_ids:
        changes["journey_ids"] = journey_ids
    if places:
        changes["places"] = places
    return changes


def _journey_ids_from(data) -> List[str]:
    ids = []
    journey = data.get("journey")
    if isinstance(journey, dict) and journey.get("journey_id"):
        ids.append(journey["journey_id"])
    for key in ("journeys", "recommendations"):
        for item in data.get(key) or []:
            if isinstance(item, dict) and item.get("journey_id"):
                ids.append(item["journey_id"])
    return ids


def _places_from(data) -> List[str]:
    places = []
    for event in data.get("events") or []:
        if isinstance(event, dict):
            area = event.get("area") or event.get("anchor_name")
            if area:
                places.append(area)
    for area in data.get("areas") or []:
        if isinstance(area, dict) and area.get("area"):
            places.append(area["area"])
    # On-demand route/place tools name an origin, destination or place, so a follow-up like
    # "what about there?" can reuse it without the traveller restating the location.
    for key in ("origin", "destination", "place"):
        item = data.get(key)
        if isinstance(item, dict) and item.get("name"):
            places.append(item["name"])
    for area in data.get("heavy_areas") or []:
        if isinstance(area, dict) and area.get("area"):
            places.append(area["area"])
    return places


def _aggregate_usage(usage_calls):
    totals = {}
    for usage in usage_calls or []:
        if not isinstance(usage, dict):
            continue
        for key, value in usage.items():
            if (key != "totalTokens" and isinstance(value, (int, float))
                    and not isinstance(value, bool)):
                totals[key] = totals.get(key, 0) + value
        total = usage.get("totalTokens")
        if isinstance(total, (int, float)) and not isinstance(total, bool):
            totals["totalTokens"] = totals.get("totalTokens", 0) + total
        else:
            input_tokens = usage.get("inputTokens")
            output_tokens = usage.get("outputTokens")
            if all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   for value in (input_tokens, output_tokens)):
                totals["totalTokens"] = totals.get("totalTokens", 0) \
                    + input_tokens + output_tokens
    return totals


def _log_turn(session, provider, selected_journey, chosen_tools, invocations,
              steps, retries, fallback, grounding_reasons, error, response, duration_ms,
              explicit_route=False, data_results=None, usage_calls=None, provider_calls=None):
    """Emit one structured, greppable diagnostic line for a turn.

    It records only what helps diagnose a turn -- which tools ran and whether they succeeded, data
    availability, retries, grounding rejections, fallback activation, stop reason, token usage and
    duration. It never records the question, the answer, the model's reasoning, a credential or a
    session token, so it is safe to leave enabled at INFO in production. Diagnostics must never
    break a turn, so a record that cannot be serialised degrades to a short summary line.
    """
    def ordered_unique(items):
        return list(dict.fromkeys(str(item) for item in items or [] if item))

    record = {
        "session": session,
        "provider": provider,
        "selected_journey": selected_journey,
        "tools_chosen": ordered_unique(chosen_tools),
        "tools_run": [{"tool": call.name, "ok": call.ok, "availability": call.availability}
                      for call in invocations],
        "data_provenance": [
            {"tool": result.get("tool"),
             "source": (result.get("data") or {}).get("data_provenance")}
            for result in data_results or []
            if isinstance(result, dict)
            and isinstance(result.get("data"), dict)
            and result["data"].get("data_provenance") is not None
        ],
        # Which tools actually returned usable evidence this turn (intent/evidence scope), so a
        # reader can tell a route turn from a journey one without the question or the answer.
        "evidence_tools": ordered_unique(
            call.name for call in invocations
            if call.ok and call.availability in ("live", "empty")),
        # Whether the message carried its own origin/destination. This is the intent-selection
        # signal for the "new route enquiry vs selected journey" failure: True means the selection
        # must not have been substituted for the route the traveller named.
        "explicit_route": bool(explicit_route),
        "steps": steps,
        "retries": retries,
        "grounded_fallback": bool(fallback),
        "grounding_reasons": ordered_unique(grounding_reasons),
        "provider_error": bool(error),
        "stop_reason": getattr(response, "stop_reason", None),
        "usage": getattr(response, "usage", None),
        "usage_calls": usage_calls or [],
        "aggregate_usage": _aggregate_usage(usage_calls),
        "provider_calls": provider_calls or [],
        "duration_ms": duration_ms,
    }
    try:
        LOG.info("%s %s", DIAGNOSTIC_PREFIX, json.dumps(record, sort_keys=True, default=str))
    except (TypeError, ValueError):                              # diagnostics never raise
        LOG.info("%s provider=%s steps=%s duration_ms=%s",
                 DIAGNOSTIC_PREFIX, provider, steps, duration_ms)


def build_agent(config: Optional[InteractionConfig] = None) -> InteractionAgent:
    """Build the agent with the configured provider and the real read-only tools."""
    return InteractionAgent(config=config)


def answer(message: str, session_id: Optional[str] = None,
           config: Optional[InteractionConfig] = None,
           journey_id: Optional[str] = None) -> AgentReply:
    """Convenience one-shot: build a default agent and answer a single message."""
    return build_agent(config).answer(message, session_id=session_id, journey_id=journey_id)
