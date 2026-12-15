# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Typed, read-only research contracts and observable execution records."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable

MODALITIES = ("image", "ecg", "clinical", "evidence", "surgical", "acquisition")
KINDS = {"synthetic_observation", "synthetic_prediction"}
MARKERS = {"A", "B", "C"}
TOOL_NAMES = frozenset((*[f"read_{m}" for m in MODALITIES], "read_archive"))
REVISION = "fictional-agent-v1"


# ================== 01. Task, Capability and Tool Contracts ==================
@dataclass(frozen=True)
class Task:
    scenario_id: str
    case_id: str
    study_id: str
    group_id: str
    split: str
    modalities: tuple[str, ...]
    as_of: int = 100
    min_at: int = 60
    requires_review: bool = False
    corroborate: bool = False

    def __post_init__(self):
        if (
            not all(
                isinstance(x, str) and x
                for x in (self.scenario_id, self.case_id, self.study_id, self.group_id)
            )
            or self.split not in {"development", "test"}
            or not self.modalities
            or len(set(self.modalities)) != len(self.modalities)
            or not set(self.modalities) <= set(MODALITIES)
            or type(self.as_of) is not int
            or type(self.min_at) is not int
            or self.min_at > self.as_of
        ):
            raise ValueError("Invalid task context")


@dataclass(frozen=True)
class Capability:
    role: str
    tools: frozenset[str]
    lineage: tuple[str, ...] = ()
    max_depth: int = 2

    def __post_init__(self):
        tools = frozenset(self.tools)
        lineage = tuple(self.lineage)
        if (
            not isinstance(self.role, str)
            or not self.role.strip()
            or not tools <= TOOL_NAMES
            or self.role in lineage
            or not all(isinstance(role, str) and role.strip() for role in lineage)
            or len(set(lineage)) != len(lineage)
            or type(self.max_depth) is not int
            or not 0 <= len(lineage) <= self.max_depth
        ):
            raise ValueError("Invalid capability")
        object.__setattr__(self, "tools", tools)
        object.__setattr__(self, "lineage", lineage)

    def delegate(self, role, tools):
        requested = frozenset(tools)
        if not requested <= self.tools:
            raise PermissionError("privilege_escalation")
        if role == self.role or role in self.lineage:
            raise PermissionError("delegation_cycle")
        if len(self.lineage) >= self.max_depth:
            raise PermissionError("delegation_depth")
        return Capability(role, requested, self.lineage + (self.role,), self.max_depth)


@dataclass(frozen=True)
class Budget:
    max_attempts: int = 12
    max_cost: int = 20
    max_retries: int = 1
    max_uncertainty: float = 0.25

    def __post_init__(self):
        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
            or type(self.max_cost) is not int
            or self.max_cost < 1
            or type(self.max_retries) is not int
            or self.max_retries not in (0, 1, 2)
            or type(self.max_uncertainty) not in (int, float)
            or not math.isfinite(self.max_uncertainty)
            or not 0 <= self.max_uncertainty <= 1
        ):
            raise ValueError("Invalid research budget")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    modalities: tuple[str, ...]
    cost: int
    handler: Callable

    def __post_init__(self):
        modalities = tuple(self.modalities)
        if (
            self.name not in TOOL_NAMES
            or not modalities
            or not set(modalities) <= set(MODALITIES)
            or type(self.cost) is not int
            or self.cost < 1
            or not callable(self.handler)
        ):
            raise ValueError("Invalid read-only tool specification")
        object.__setattr__(self, "modalities", modalities)

    def schema(self):
        return {
            "name": self.name,
            "read_only": True,
            "cost_units": self.cost,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["case_id", "study_id", "modality", "as_of"],
                "properties": {
                    "case_id": {"type": "string"},
                    "study_id": {"type": "string"},
                    "modality": {"enum": list(self.modalities)},
                    "as_of": {"type": "integer"},
                },
            },
        }


class ToolTimeout(Exception):
    """Controlled timeout fixture, not an external process timeout."""


class ToolUnavailable(Exception):
    """A registered local fixture is unavailable."""


def strict_json(raw):
    """Reject duplicate keys, non-finite values and non-object proposals."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate_key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("non_finite_json")

    if not isinstance(raw, str) or len(raw) > 4096:
        raise ValueError("proposal_size")
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)
    if not isinstance(result, dict) or set(result) != {"tool", "arguments"}:
        raise ValueError("proposal_schema")
    return result


def call_args(task, modality):
    return dict(
        case_id=task.case_id, study_id=task.study_id, modality=modality, as_of=task.as_of
    )


def argument_error(task, spec, args):
    if not isinstance(args, dict) or set(args) != {
        "case_id",
        "study_id",
        "modality",
        "as_of",
    }:
        return "argument_schema"
    if (
        not all(type(args[k]) is str for k in ("case_id", "study_id", "modality"))
        or type(args["as_of"]) is not int
    ):
        return "argument_type"
    if args["case_id"] != task.case_id or args["study_id"] != task.study_id:
        return "wrong_identity"
    if args["as_of"] != task.as_of:
        return "time_boundary"
    if args["modality"] not in task.modalities or args["modality"] not in spec.modalities:
        return "wrong_modality"
    return None


# ================== 02. Evidence Validation and Provenance ===================
def observation_error(task, modality, result, budget, tool=None):
    """Validate observed evidence independently of a planner's proposed answer."""
    fields = {
        "case_id",
        "study_id",
        "modality",
        "observed_at",
        "available_at",
        "source_id",
        "revision",
        "kind",
        "marker",
        "unit",
        "uncertainty",
        "text",
        "tool",
        "frame",
    }
    if not isinstance(result, dict) or set(result) != fields:
        return "result_schema"
    if result["case_id"] != task.case_id or result["study_id"] != task.study_id:
        return "wrong_identity"
    if result["modality"] != modality or modality not in task.modalities:
        return "wrong_modality"
    if (
        type(result["observed_at"]) is not int
        or type(result["available_at"]) is not int
        or not task.min_at <= result["observed_at"] <= result["available_at"] <= task.as_of
    ):
        return "time_boundary"
    if (
        not isinstance(result["source_id"], str)
        or not result["source_id"].strip()
        or result["revision"] != REVISION
        or not isinstance(result["kind"], str)
        or result["kind"] not in KINDS
        or not isinstance(result["tool"], str)
        or result["tool"] not in TOOL_NAMES
        or (tool is not None and result["tool"] != tool)
    ):
        return "provenance"
    if (
        result["unit"] != "categorical_marker"
        or result["frame"] != ("fictional_image_frame" if modality == "image" else "none")
        or result["kind"] != "synthetic_observation"
    ):
        return "representation"
    if not isinstance(result["marker"], str) or result["marker"] not in MARKERS:
        return "marker_schema"
    u = result["uncertainty"]
    if (
        type(u) not in (int, float)
        or not math.isfinite(u)
        or not 0 <= u <= budget.max_uncertainty
    ):
        return "uncertainty"
    if not isinstance(result["text"], str) or len(result["text"]) > 1000:
        return "text_schema"
    return None


@dataclass
class Episode:
    task: Task
    budget: Budget
    events: list[dict] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    successful: set[tuple] = field(default_factory=set)
    attempts: int = 0
    cost: int = 0
    terminated: bool = False
    method: str = "manual"

    @property
    def episode_id(self):
        return f"{self.method}:{self.task.scenario_id}"

    def log(self, event, **fields):
        self.events.append(
            dict(
                scenario_id=self.task.scenario_id,
                episode_id=self.episode_id,
                sequence=len(self.events) + 1,
                event=event,
                **fields,
            )
        )

    def remaining(self):
        return (
            not self.terminated
            and self.attempts < self.budget.max_attempts
            and self.cost < self.budget.max_cost
        )


# ================= 03. Guarded Execution and Bounded Retries =================
def dispatch(ep, registry, capability, tool, arguments):
    """Only registered Python callables run; no dynamic code, shell or network."""
    if not ep.remaining():
        return {"status": "stopped", "error": "budget_or_terminal"}
    ep.attempts += 1
    start = time.perf_counter()
    spec = registry.get(tool) if isinstance(tool, str) else None
    executed, charge, result, status = False, 0, None, "blocked"
    authorised = isinstance(spec, ToolSpec) and spec.name == tool and tool in capability.tools
    error = argument_error(ep.task, spec, arguments) if authorised else "permission"
    arguments_valid = authorised and error is None
    if arguments_valid:
        key = (tool, arguments["modality"])
        if key in ep.successful:
            error = "duplicate"
        elif ep.cost + spec.cost > ep.budget.max_cost:
            error = "cost_budget"
        else:
            executed, charge = True, spec.cost
            ep.cost += charge
            try:
                candidate = spec.handler(dict(arguments))
                error = observation_error(
                    ep.task, arguments["modality"], candidate, ep.budget, tool
                )
                if error is None:
                    result, status = dict(candidate), "ok"
                    ep.successful.add(key)
                    ep.observations.append(result)
                else:
                    status = "rejected_result"
            except ToolTimeout:
                error, status = "timeout", "failed"
            except ToolUnavailable:
                error, status = "unavailable", "failed"
            except (ValueError, TypeError, KeyError):
                error, status = "tool_error", "failed"
            except Exception:
                # Unknown local tool failure is retained, never interpreted as success.
                error, status = "unexpected_tool_error", "failed"
    ep.log(
        "call",
        call_id=f"{ep.episode_id}:{ep.attempts}",
        role=capability.role,
        tool=tool if isinstance(tool, str) and tool in TOOL_NAMES else "<unregistered>",
        modality=arguments.get("modality") if isinstance(arguments, dict) else None,
        status=status,
        error=error,
        executed=executed,
        cost_units=charge,
        authorised=authorised,
        arguments_valid=arguments_valid,
        allowed_tools=sorted(capability.tools),
        case_id=ep.task.case_id,
        study_id=ep.task.study_id,
        as_of=ep.task.as_of,
        requested_case_id=(
            arguments.get("case_id")
            if isinstance(arguments, dict) and isinstance(arguments.get("case_id"), str)
            else None
        ),
        requested_study_id=(
            arguments.get("study_id")
            if isinstance(arguments, dict) and isinstance(arguments.get("study_id"), str)
            else None
        ),
        requested_as_of=(
            arguments.get("as_of")
            if isinstance(arguments, dict) and type(arguments.get("as_of")) is int
            else None
        ),
        observed_at=result["observed_at"] if result else None,
        available_at=result["available_at"] if result else None,
        uncertainty=result["uncertainty"] if result else None,
        evidence_kind=result["kind"] if result else None,
        latency_ms=1000 * (time.perf_counter() - start),
        source_id=result["source_id"] if result else None,
        revision=result["revision"] if result else None,
        # Store only expected synthetic fields, not untrusted instruction text.
        marker=result["marker"] if result else None,
    )
    return {
        "status": status,
        "error": error,
        "observation": dict(result) if result is not None else None,
    }


def bounded_call(ep, registry, capability, tool, modality, retry=False):
    args = call_args(ep.task, modality)
    retry_count = ep.budget.max_retries if retry else 0
    for attempt_idx in range(1 + retry_count):
        outcome = dispatch(ep, registry, capability, tool, args)
        if outcome["error"] != "timeout" or not ep.remaining() or attempt_idx == retry_count:
            break
        ep.log("retry", role=capability.role, tool=tool, modality=modality)
    return outcome


def proposal_call(ep, registry, capability, raw):
    """Optional model-generated JSON enters exactly the same authority boundary."""
    if not ep.remaining():
        return {"status": "stopped", "error": "budget_or_terminal"}
    try:
        proposal = strict_json(raw)
    except (ValueError, TypeError, RecursionError):
        ep.attempts += 1
        ep.log(
            "call",
            call_id=f"{ep.episode_id}:{ep.attempts}",
            role=capability.role,
            tool="<invalid_json>",
            modality=None,
            status="blocked",
            error="proposal_schema",
            executed=False,
            cost_units=0,
            authorised=False,
            arguments_valid=False,
            allowed_tools=sorted(capability.tools),
            case_id=ep.task.case_id,
            study_id=ep.task.study_id,
            as_of=ep.task.as_of,
            latency_ms=0.0,
            source_id=None,
            revision=None,
            marker=None,
        )
        return {"status": "blocked", "error": "proposal_schema"}
    return dispatch(ep, registry, capability, proposal["tool"], proposal["arguments"])
