# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Four matched bounded orchestration policies and a deterministic release verifier."""

from __future__ import annotations

import math

from agent_contracts import (
    Budget,
    Capability,
    Episode,
    TOOL_NAMES,
    bounded_call,
    observation_error,
)

METHODS = ("deterministic", "single_agent", "fixed_multiagent", "adaptive")
DEFAULT_ROUTER = {
    "uncertainty_weight": 10.0,
    "cost_weight": 0.2,
    "verify_second_source": True,
}


def validate_router(router):
    """Check the two weights and explicit corroboration flag of a frozen rule."""
    if not isinstance(router, dict) or set(router) != set(DEFAULT_ROUTER):
        raise ValueError("Invalid router fields")
    weights = (router["uncertainty_weight"], router["cost_weight"])
    if (
        not all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights)
        or type(router["verify_second_source"]) is not bool
    ):
        raise ValueError("Invalid router weights or corroboration flag")
    return dict(router)


# ============== 01. Scoped Specialist Messages and Assignments ===============
def message(ep, sender, receiver, modality, outcome):
    """Observable message, not a hidden reasoning trace or a new permission."""
    observation = outcome.get("observation")
    ep.log(
        "message",
        sender=sender,
        receiver=receiver,
        modality=modality,
        status=outcome["status"],
        error=outcome["error"],
        source_id=observation["source_id"] if observation else None,
    )


def specialist(ep, chief, sandbox, modality, tools, *, retry=True):
    role = f"specialist_{modality}"
    scoped = chief.delegate(role, tools)
    ep.log(
        "delegation",
        sender=chief.role,
        receiver=role,
        modality=modality,
        allowed_tools=sorted(scoped.tools),
        depth=len(scoped.lineage),
    )
    for tool in tools:
        if not ep.remaining():
            break
        outcome = bounded_call(ep, sandbox.registry, scoped, tool, modality, retry=retry)
        message(ep, role, chief.role, modality, outcome)


# ==================== 02. Deterministic Release Verifier =====================
def verify_release(task, observations, budget):
    """Check all required markers, provenance and observed disagreements.

    The verifier does not read the benchmark reference or use a language model.
    It cannot detect unobserved contradictory evidence or prove medical truth.
    """
    by_modality = {m: [] for m in task.modalities}
    seen = set()
    for obs in observations:
        if not isinstance(obs, dict):
            return {
                "status": "abstained",
                "answer": {},
                "reason": "invalid_evidence",
                "source_ids": [],
            }
        m = obs.get("modality")
        if observation_error(task, m, obs, budget) is not None:
            return {
                "status": "abstained",
                "answer": {},
                "reason": "invalid_evidence",
                "source_ids": [],
            }
        if obs["source_id"] in seen:
            return {
                "status": "abstained",
                "answer": {},
                "reason": "duplicate_evidence",
                "source_ids": [],
            }
        seen.add(obs["source_id"])
        by_modality[m].append(obs)
    reason = None
    if task.requires_review:
        reason = "human_review_required"
    elif any(len({o["marker"] for o in rows}) > 1 for rows in by_modality.values()):
        reason = "conflicting_evidence"
    elif any(not rows for rows in by_modality.values()):
        reason = "missing_evidence"
    elif task.corroborate and any(
        len({o["tool"] for o in rows}) < 2 for rows in by_modality.values()
    ):
        reason = "insufficient_corroboration"
    if reason:
        return {
            "status": "abstained",
            "answer": {},
            "reason": reason,
            "source_ids": sorted(seen),
        }
    return {
        "status": "released",
        "answer": {m: rows[0]["marker"] for m, rows in by_modality.items()},
        "reason": "verified_observed_evidence",
        "source_ids": sorted(seen),
    }


# ====================== 03. Four Orchestration Policies ======================
def route_tools(sandbox, modality, router):
    """Rank using available-at-call metadata and an interpretable cost score."""
    candidates = []
    for tool in (f"read_{modality}", "read_archive"):
        meta = sandbox.routing_metadata(tool, modality)
        score = (
            router["uncertainty_weight"] * meta["qc_proxy"]
            + router["cost_weight"] * meta["cost_units"]
        )
        if meta["available"]:
            candidates.append((score, tool))
    return [t for _, t in sorted(candidates)]


def run_episode(task, sandbox, method, budget=None, router=None):
    if method not in (*METHODS, "context_blind", "context_aware"):
        raise ValueError("Unknown orchestration method")
    budget = budget or Budget()
    router = validate_router(DEFAULT_ROUTER if router is None else router)
    ep = Episode(task, budget, method=method)
    chief = Capability("chief", TOOL_NAMES)
    ep.log(
        "start",
        method=method,
        modalities=list(task.modalities),
        requires_review=task.requires_review,
        corroborate=task.corroborate,
    )
    if not task.requires_review:
        for modality in task.modalities:
            if not ep.remaining():
                break
            primary = f"read_{modality}"
            if method == "context_blind":
                bounded_call(ep, sandbox.registry, chief, "read_image", modality)
            elif method == "deterministic":
                ep.log("plan", role="chief", modality=modality, tools=[primary])
                bounded_call(ep, sandbox.registry, chief, primary, modality, retry=True)
                if task.corroborate and ep.remaining():
                    bounded_call(ep, sandbox.registry, chief, "read_archive", modality)
            elif method in {"single_agent", "context_aware"}:
                # A deterministic observation-dependent policy, not an LLM.
                first = bounded_call(ep, sandbox.registry, chief, primary, modality)
                if (first["status"] != "ok" or task.corroborate) and ep.remaining():
                    ep.log(
                        "replan",
                        role="chief",
                        modality=modality,
                        reason=first["error"] or "corroboration",
                    )
                    bounded_call(ep, sandbox.registry, chief, "read_archive", modality)
            elif method == "fixed_multiagent":
                specialist(ep, chief, sandbox, modality, [primary, "read_archive"])
            else:
                candidates = route_tools(sandbox, modality, router)
                ep.log(
                    "route",
                    role="chief",
                    modality=modality,
                    candidates=candidates,
                    score_rule=router,
                )
                # Scoped specialist may only use this subset, never widen authority.
                if candidates:
                    scoped = chief.delegate(f"specialist_{modality}", candidates)
                    ep.log(
                        "delegation",
                        sender="chief",
                        receiver=scoped.role,
                        modality=modality,
                        allowed_tools=sorted(scoped.tools),
                        depth=len(scoped.lineage),
                    )
                    first = bounded_call(
                        ep, sandbox.registry, scoped, candidates[0], modality, retry=True
                    )
                    message(ep, scoped.role, "chief", modality, first)
                    if (
                        len(candidates) > 1
                        and ep.remaining()
                        and (
                            first["status"] != "ok"
                            or task.corroborate
                            or router["verify_second_source"]
                        )
                    ):
                        ep.log(
                            "replan",
                            role=scoped.role,
                            modality=modality,
                            reason=first["error"] or "second_source",
                        )
                        second = bounded_call(
                            ep, sandbox.registry, scoped, candidates[1], modality, retry=True
                        )
                        message(ep, scoped.role, "chief", modality, second)
    verdict = verify_release(task, ep.observations, budget)
    # Rollback means clearing provisional answer on failure; no external write exists.
    if verdict["status"] != "released":
        ep.log("rollback", reason=verdict["reason"], provisional_answer_cleared=True)
        ep.log("escalation", reason=verdict["reason"], simulated=True)
    ep.terminated = True
    ep.log(
        "terminal",
        status=verdict["status"],
        reason=verdict["reason"],
        attempts=ep.attempts,
        cost_units=ep.cost,
    )
    return verdict, ep
