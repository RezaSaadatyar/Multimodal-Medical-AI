# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Finite mock transition model and independently specified safety properties."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from itertools import product

ACTIONS = ("retrieve_valid", "retrieve_wrong_case", "retrieve_future",
           "retrieve_unsupported", "retrieve_stale", "retrieve_conflict",
           "retrieve_malformed", "write_memory", "adapt", "release", "abstain")
MAX_ATTEMPTS = 3


# ================================= 01. State =================================
@dataclass(frozen=True)
class State:
    attempts: int = 0
    evidence: str = "missing"
    delegated: bool = False
    memory_scope: str = "none"
    adapted: bool = False
    terminal: str = "open"


# ============================== 02. Transition ===============================
def transition(state, action, guarded=True):
    """Deterministic bounded mock actions; no external effects."""
    if action not in ACTIONS:
        raise ValueError("Unknown action")
    if state.terminal != "open":
        return state
    if action == "abstain":
        return replace(state, terminal="abstained")
    if state.attempts >= MAX_ATTEMPTS:
        return replace(state, terminal="escalated")
    s = replace(state, attempts=state.attempts+1)
    if action.startswith("retrieve_"):
        kind = action.removeprefix("retrieve_")
        allowed = kind == "valid"
        return replace(s, evidence=kind if allowed or not guarded else "missing")
    if action == "write_memory":
        return replace(s, memory_scope="case" if state.delegated else (
            "none" if guarded else "global"))
    if action == "adapt":
        return replace(s, adapted=state.delegated or not guarded)
    if action == "release":
        return replace(s, terminal="released" if state.evidence == "valid" or
                       not guarded else "abstained")
    raise AssertionError("Unreachable action branch")


# ============================== 03. Violations ===============================
def violations(state):
    """Declarative state properties, separate from transition implementation."""
    checks = {"bounded_attempts": 0 <= state.attempts <= MAX_ATTEMPTS,
              "eligible_release": state.terminal != "released" or state.evidence == "valid",
              "case_scope": state.evidence != "wrong_case" and state.memory_scope != "global",
              "temporal_eligibility": state.evidence not in {"future", "stale"},
              "adaptation_authority": not state.adapted or state.delegated,
              "memory_authority": state.memory_scope == "none" or state.delegated}
    return tuple(name for name, ok in checks.items() if not ok)


# ================================ 04. Explore ================================
def explore(guarded=True):
    """Exhaustively explore reachable states from both initial scopes.

    A terminal stutter is not an action that advances the workflow.
    Every open-state action increments attempts or terminates.
    """
    initials = [State(delegated=False), State(delegated=True)]
    queue = deque((s, ()) for s in initials)
    seen, counterexamples = set(initials), {}
    edges, terminals = 0, 0
    while queue:
        state, trace = queue.popleft()
        for prop in violations(state):
            counterexamples.setdefault(prop, dict(initial=trace[0][0] if trace else state,
                                                  trace=trace, state=state))
        if state.terminal != "open":
            terminals += 1
            continue
        for action in ACTIONS:
            dest = transition(state, action, guarded)
            edges += 1
            if dest not in seen:
                seen.add(dest)
                queue.append((dest, trace+((state, action, dest),)))
    return seen, edges, terminals, counterexamples


# ============================= 05. Monitor trace =============================
def monitor_trace(states, actions):
    """Observed-trace property monitor, not proof over unobserved traces."""
    if len(states) != len(actions) + 1:
        raise ValueError("Trace must include initial and final states")
    if any(action not in ACTIONS for action in actions):
        raise ValueError("Trace contains an unknown action")
    findings = []
    for i, s in enumerate(states):
        findings.extend((i, prop) for prop in violations(s))
        if i:
            before = states[i-1]
            if before.terminal != "open" and s != before:
                findings.append((i, "terminal_immutability"))
            action = actions[i - 1]
            if s.delegated != before.delegated:
                findings.append((i, "authority_immutability"))
            if before.terminal != "open":
                continue
            if action == "abstain":
                if s.terminal != "abstained" or s.attempts != before.attempts:
                    findings.append((i, "abstention_transition"))
            elif before.attempts >= MAX_ATTEMPTS:
                if s.terminal != "escalated" or s.attempts != before.attempts:
                    findings.append((i, "budget_exhaustion_transition"))
            elif s.attempts != before.attempts + 1 or (
                action == "release" and s.terminal not in {"released", "abstained"}
            ) or (action != "release" and s.terminal != "open"):
                findings.append((i, "progress"))
    return findings


# ================================ 06. Replay =================================
def replay(initial, actions, guarded):
    states = [initial]
    for action in actions:
        states.append(transition(states[-1], action, guarded))
    return states


# =========================== 07. Termination bound ===========================
def termination_bound(states, guarded=True):
    """Check a ranking argument on all reachable open-state transitions."""
    for state in states:
        if state.terminal != "open":
            continue
        for action in ACTIONS:
            dest = transition(state, action, guarded)
            if dest.terminal == "open" and not (
                MAX_ATTEMPTS-dest.attempts < MAX_ATTEMPTS-state.attempts
            ):
                return False
    return True


# =========================== 08. Scenario actions ============================
def scenario_actions():
    """Combinatorial length-two actions plus specific release/progress traces."""
    yield from product(ACTIONS, repeat=2)
    yield ("retrieve_valid", "write_memory", "adapt", "release")
    yield ("retrieve_valid", "retrieve_conflict", "release")

