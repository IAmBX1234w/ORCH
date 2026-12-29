"""Run-time hierarchy restructuring for ORCH.

Three modes. ``stranded_carrier`` (naive) and ``balanced_carrier`` are fixed rules written by hand
(naive: whole stranded team into ONE donor; balanced: its workers are spread over ALL donors by load per
helicopter, the hand-coded ceiling for multi-loss scenarios); ``critic`` asks ORCH's own
generator + structure critic for a new hierarchy when a worker is destroyed (see
``CriticRestructurer`` at the bottom of this file).

The ``stranded_carrier`` rule:

    A team started with at least one helicopter. Every helicopter in it is now
    destroyed, but it still has living firefighters (passengers). Another team
    still has a living helicopter.

Response: merge the stranded team into the donor team. Its living workers are
re-parented to the donor manager, the emptied manager is retired (it stops
running and is detached from its parent), and the donor and the parent get an
ALERT so their next status phase replans. The hierarchy graph (adjacency
matrix) is edited in place because the phase scheduler reads it every step.

Teams that never had a helicopter (e.g. ground squads in Scale_Level_Complex)
are never touched, so the trigger is inert there.

Off by default. Enable with ``++envs.restructure=stranded_carrier`` or ``=critic``.
This module is plain Python (no simulator or LLM imports) so it can be tested alone.
"""

from typing import Any, Callable, Dict, List, Optional

FIREFIGHTER = 0
HELICOPTER = 3
MODES = {"none", "stranded_carrier", "balanced_carrier", "critic"}
ALERT_TTL_STEPS = 2  # how many timesteps a manager keeps seeing the alert


def _is_worker(agent: Any) -> bool:
    return getattr(agent, "type", -1) in (0, 1, 2, 3)


def _alive(agent: Any) -> bool:
    return bool(getattr(agent, "alive", True))


def add_alert(agent: Any, text: str, t: int) -> None:
    """Attach a restructuring alert that managers show in their next status phase."""
    alerts = getattr(agent, "restructure_alerts", None)
    if alerts is None:
        alerts = []
        agent.restructure_alerts = alerts
    alerts.append((text, t + ALERT_TTL_STEPS))


def current_alerts(agent: Any, t: int) -> List[str]:
    """Alert texts still valid at timestep ``t``; expired ones are dropped."""
    alerts = getattr(agent, "restructure_alerts", None)
    if not alerts:
        return []
    alerts[:] = [(text, until) for text, until in alerts if t <= until]
    return [text for text, _ in alerts]


class StrandedCarrierRestructurer:
    def __init__(self, agents: List[Any], graph: List[List[int]],
                 log: Callable[[int, Dict[str, Any]], None] = None, balanced: bool = False):
        self.balanced = balanced
        self.agents = agents
        self.graph = graph
        self.log = log or (lambda t, event: None)
        # Teams that started with a helicopter are the only ones that can be stranded.
        self.started_with_carrier = {
            a.id for a in agents
            if getattr(a, "type", 0) == -1
            and any(_is_worker(c) and c.type == HELICOPTER for c in a.children)
        }
        self.events: List[Dict[str, Any]] = []
        self._warned_no_donor = set()

    # ------------------------------------------------------------------
    def _team_managers(self):
        return [a for a in self.agents
                if getattr(a, "type", 0) == -1
                and not getattr(a, "retired", False)
                and any(_is_worker(c) for c in a.children)]

    @staticmethod
    def _living(manager, worker_type: Optional[int] = None):
        return [c for c in manager.children
                if _is_worker(c) and _alive(c) and (worker_type is None or c.type == worker_type)]

    def is_stranded(self, manager) -> bool:
        return (manager.id in self.started_with_carrier
                and not self._living(manager, HELICOPTER)
                and bool(self._living(manager, FIREFIGHTER)))

    def _pick_donor(self, stranded):
        candidates = [m for m in self._team_managers()
                      if m is not stranded and self._living(m, HELICOPTER)]
        if not candidates:
            return None
        # Prefer a donor under the same parent, then the one with the most carriers.
        candidates.sort(key=lambda m: (m.parent is not stranded.parent,
                                       -len(self._living(m, HELICOPTER)), m.id))
        return candidates[0]

    # ------------------------------------------------------------------
    def step(self, t: int) -> List[Dict[str, Any]]:
        """Check every team once; returns the restructure events fired at this step."""
        fired = []
        for manager in self._team_managers():
            if not self.is_stranded(manager):
                continue
            donor = self._pick_donor(manager)
            if donor is not None and self.balanced:
                fired.append(self._merge_balanced(manager, t))
                continue
            if donor is None:
                if manager.id not in self._warned_no_donor:
                    self._warned_no_donor.add(manager.id)
                    event = {"t": t, "action": "no_donor", "stranded": manager.name,
                             "detail": f"{manager.name} lost its carrier and no team has a helicopter"}
                    self.events.append(event); fired.append(event); self.log(t, event)
                continue
            fired.append(self._merge(manager, donor, t))
        return fired

    def _donor_candidates(self, stranded):
        return [m for m in self._team_managers() if m is not stranded and self._living(m, HELICOPTER)]

    def _merge_balanced(self, stranded, t: int) -> Dict[str, Any]:
        """Spread the stranded team's living workers over every team that still has a helicopter,
        always giving the next worker to the donor with the lowest load per helicopter."""
        donors = self._donor_candidates(stranded)
        moved = [c for c in stranded.children if _is_worker(c) and _alive(c)]
        load = {d.id: len(self._living(d)) - len(self._living(d, HELICOPTER)) for d in donors}
        carriers = {d.id: len(self._living(d, HELICOPTER)) for d in donors}
        received = {d.id: [] for d in donors}
        for worker in moved:
            donor = min(donors, key=lambda d: (load[d.id] / carriers[d.id], d.id))
            stranded.children.remove(worker)
            self._edge(stranded, worker, 0)
            donor.children.append(worker)
            self._edge(donor, worker, 1)
            worker.parent = donor
            load[donor.id] += 1
            received[donor.id].append(worker)

        stranded.retired = True
        parent = stranded.parent
        if parent is not None:
            if stranded in parent.children:
                parent.children.remove(stranded)
            self._edge(parent, stranded, 0)
        stranded.parent = None

        summary = []
        for d in donors:
            if not received[d.id]:
                continue
            names = ", ".join(w.name for w in received[d.id])
            summary.append(f"{d.name}: {names}")
            add_alert(d, (
                f"RESTRUCTURE: {stranded.team_name} lost its only helicopter and was split across the teams that "
                f"still have one. New members now under your command: {names}. "
                f"Re-plan: use your helicopter(s) to transport them. Rewrite tasks for ALL members."), t)
        if parent is not None:
            add_alert(parent, (
                f"RESTRUCTURE: {stranded.team_name} no longer exists. Its workers were redistributed: "
                + "; ".join(summary) + ". Direct all tasks for them to their new managers."), t)
        event = {"t": t, "action": "merge_balanced", "stranded": stranded.name,
                 "donors": {d.name: [w.name for w in received[d.id]] for d in donors},
                 "moved": [w.name for w in moved],
                 "detail": f"{stranded.name} ({stranded.team_name}) split across donors: " + "; ".join(summary)}
        self.events.append(event)
        self.log(t, event)
        return event

    def _edge(self, parent, child, value: int) -> None:
        self.graph[parent.id - 1][child.id - 1] = value

    def _merge(self, stranded, donor, t: int) -> Dict[str, Any]:
        moved = [c for c in stranded.children if _is_worker(c) and _alive(c)]
        for worker in moved:
            stranded.children.remove(worker)
            self._edge(stranded, worker, 0)
            donor.children.append(worker)
            self._edge(donor, worker, 1)
            worker.parent = donor

        # Retire the emptied manager and detach it so nothing schedules or consults it.
        stranded.retired = True
        parent = stranded.parent
        if parent is not None:
            if stranded in parent.children:
                parent.children.remove(stranded)
            self._edge(parent, stranded, 0)
        stranded.parent = None

        moved_names = ", ".join(w.name for w in moved)
        donor_alert = (
            f"RESTRUCTURE: {stranded.team_name} lost its only helicopter and was merged into your team. "
            f"New members now under your command: {moved_names}. "
            f"Re-plan: use your helicopter(s) to transport them. Rewrite tasks for ALL members."
        )
        add_alert(donor, donor_alert, t)
        if parent is not None and parent is not donor:
            add_alert(parent, (
                f"RESTRUCTURE: {stranded.team_name} no longer exists. Its workers now belong to "
                f"{donor.team_name} ({donor.name}). Direct all tasks for them to {donor.name}."), t)

        event = {
            "t": t, "action": "merge", "stranded": stranded.name, "donor": donor.name,
            "moved": [w.name for w in moved],
            "detail": f"{stranded.name} ({stranded.team_name}) merged into {donor.name} ({donor.team_name}); "
                      f"moved {moved_names}",
        }
        self.events.append(event)
        self.log(t, event)
        return event


# ======================================================================
# Critic-driven restructuring
# ======================================================================
import re as _re

ALL_TYPES = {0: "firefighter", 1: "bulldozer", 2: "drone", 3: "helicopter"}


def _flatten_structure(structure: Dict[str, Any]):
    """Return (managers, root_index): managers is a preorder list of
    {"team_name","manager_type","workers":{type:count},"submanagers":[indices]}."""
    managers: List[Dict[str, Any]] = []

    def walk(node):
        if "root_manager" in node:
            node = node["root_manager"]
        idx = len(managers)
        entry = {"team_name": node.get("team_name", f"Team {idx}"),
                 "manager_type": node.get("manager_type", "horizontal"),
                 "workers": {}, "submanagers": []}
        managers.append(entry)
        for child in node.get("children", []):
            if child.get("type") == "worker":
                wt = child["worker_type"]
                entry["workers"][wt] = entry["workers"].get(wt, 0) + int(child.get("count", 1))
            elif child.get("type") == "manager":
                entry["submanagers"].append(walk(child))
            else:
                raise ValueError(f"Unknown child node: {child}")
        return idx

    root = walk(structure)
    return managers, root


class CriticRestructurer:
    """When workers are destroyed, ask the generator + critic for a new hierarchy over the
    survivors and apply it only if the critic approves.

    ``propose(worker_counts, mission_text) -> (structure, approved, attempts, critic_version)``
    is injected so this class stays testable without an LLM. The new hierarchy reuses the
    existing manager objects (their classes are fixed); extra managers are retired and a
    structure that needs more managers than exist is refused. No task plan is written for
    the managers: the alert only states the failure and the new membership.
    """

    def __init__(self, agents: List[Any], graph: List[List[int]], propose: Callable,
                 mission_text: str = "", log: Callable[[int, Dict[str, Any]], None] = None,
                 apply_unapproved: bool = False):
        self.agents = agents
        self.graph = graph
        self.propose = propose
        self.mission_text = mission_text
        # False: apply only critic-approved structures. True: also apply the last proposal when the
        # critic never approves, which is what ORCH itself does when it builds the first hierarchy.
        self.apply_unapproved = apply_unapproved
        self.log = log or (lambda t, event: None)
        self.events: List[Dict[str, Any]] = []
        self.handled = {a.id for a in agents if _is_worker(a) and not _alive(a)}
        leaders = [a for a in agents if getattr(a, "leader", False)]
        self.root = leaders[0] if leaders else agents[-1]

    def _managers(self):
        return [a for a in self.agents if getattr(a, "type", 0) == -1 and not getattr(a, "retired", False)]

    def _record(self, t, action, detail, **extra):
        event = {"t": t, "action": action, "detail": detail}
        event.update(extra)
        self.events.append(event)
        self.log(t, event)
        return event

    def step(self, t: int) -> List[Dict[str, Any]]:
        newly = [a for a in self.agents if _is_worker(a) and not _alive(a) and a.id not in self.handled]
        if not newly:
            return []
        self.handled.update(a.id for a in newly)
        return [self._respond(newly, t)]

    # ------------------------------------------------------------------
    def _describe_teams(self) -> str:
        lines = []
        for m in self._managers():
            kids = [c for c in m.children if _is_worker(c) and _alive(c)]
            if m is not self.root and kids:
                lines.append(f"{m.team_name} ({m.name}): " + ", ".join(
                    f"{c.name} [{ALL_TYPES.get(c.type)}]" for c in kids))
        return "; ".join(lines) if lines else "no sub-teams"

    def _respond(self, newly, t):
        living = [a for a in self.agents if _is_worker(a) and _alive(a)]
        counts = {name: 0 for name in ALL_TYPES.values()}
        for w in living:
            counts[ALL_TYPES[w.type]] += 1
        lost = ", ".join(f"{a.name} [{ALL_TYPES.get(a.type)}]" for a in newly)
        mission = (f"{self.mission_text}\n\nSITUATION UPDATE at timestep {t}: the following agents were destroyed "
                   f"and are no longer available: {lost}. Design the team for the REMAINING agents only. "
                   f"Teams before the loss: {self._describe_teams()}.")
        try:
            structure, approved, attempts, version = self.propose(counts, mission)
        except Exception as exc:  # never crash the simulation over a restructuring failure
            return self._record(t, "error", f"proposal failed: {type(exc).__name__}: {exc}", lost=[a.name for a in newly])
        base = dict(lost=[a.name for a in newly], attempts=attempts, approved=bool(approved),
                    critic_version=version, proposed_structure=structure, worker_counts=counts)
        if not approved and not self.apply_unapproved:
            return self._record(t, "rejected", f"critic did not approve a new hierarchy after {attempts} attempt(s); "
                                f"hierarchy unchanged (lost {lost})", **base)
        try:
            event = self._apply(structure, living, newly, t, base)
            if not approved:
                event["action"] = "applied_unapproved" if event["action"] == "applied" else event["action"]
            return event
        except ValueError as exc:
            return self._record(t, "refused", f"approved structure could not be applied: {exc}", **base)

    def _apply(self, structure, living, newly, t, base):
        managers, root_idx = _flatten_structure(structure)
        by_type: Dict[str, List[Any]] = {name: [] for name in ALL_TYPES.values()}
        for w in sorted(living, key=lambda a: a.id):
            by_type[ALL_TYPES[w.type]].append(w)
        # assign concrete workers to each new manager, preferring workers already together
        assigned: Dict[int, List[Any]] = {i: [] for i in range(len(managers))}
        for i, m in enumerate(managers):
            for wt, n in m["workers"].items():
                if wt not in by_type or len(by_type[wt]) < n:
                    raise ValueError(f"structure needs {n} {wt}(s), only {len(by_type.get(wt, []))} alive")
                pool = by_type[wt]
                chosen = pool[:n]
                assigned[i].extend(chosen)
                del pool[:n]
        leftover = sum(len(v) for v in by_type.values())
        if leftover:
            raise ValueError(f"{leftover} living worker(s) not placed in the structure")

        old_managers = [m for m in self._managers() if m is not self.root]
        needed = len(managers) - 1
        if needed > len(old_managers):
            raise ValueError(f"structure needs {needed} sub-managers but only {len(old_managers)} exist")

        # map new sub-managers onto existing manager objects, best overlap first
        def team_workers(i):
            ids = {w.id for w in assigned[i]}
            for s in managers[i]["submanagers"]:
                ids |= team_workers(s)
            return ids

        mapping = {root_idx: self.root}
        free = list(old_managers)
        for i in range(len(managers)):
            if i == root_idx:
                continue
            members = team_workers(i)
            free.sort(key=lambda m: (-len({c.id for c in m.children if _is_worker(c)} & members), m.id))
            mapping[i] = free.pop(0)
        retired = free

        before = {w.id: w.parent.id if w.parent else None for w in living}
        before_mgr = {m.id: m.parent.id if m.parent else None for m in old_managers}

        # detach living workers and live managers from every manager, then re-attach
        def clear(mgr):
            keep = []
            for c in mgr.children:
                if (_is_worker(c) and _alive(c)) or (getattr(c, "type", 0) == -1):
                    self.graph[mgr.id - 1][c.id - 1] = 0
                else:
                    keep.append(c)  # dead workers stay where they were
            mgr.children[:] = keep

        for mgr in [self.root] + old_managers:
            clear(mgr)

        def attach(parent, child):
            parent.children.append(child)
            child.parent = parent
            self.graph[parent.id - 1][child.id - 1] = 1

        assignment = {}
        for i, mgr in mapping.items():
            if i != root_idx:
                mgr.team_name = managers[i]["team_name"]
            for w in assigned[i]:
                attach(mgr, w)
            for s in managers[i]["submanagers"]:
                attach(mgr, mapping[s])
            assignment[mgr.name] = [c.name for c in mgr.children if _is_worker(c) and _alive(c)] + \
                                   [c.name for c in mgr.children if getattr(c, "type", 0) == -1]
        for m in retired:
            m.retired = True
            m.parent = None

        after = {w.id: w.parent.id if w.parent else None for w in living}
        after_mgr = {m.id: m.parent.id if m.parent else None for m in mapping.values() if m is not self.root}
        changed = before != after or any(before_mgr.get(k) != v for k, v in after_mgr.items()) or bool(retired)

        type_note = []
        for i, mgr in mapping.items():
            want = managers[i]["manager_type"]
            have = "horizontal" if mgr.__class__.__name__ == "HorizontalManagerAgent" else "full"
            if mgr is not self.root and want != have:
                type_note.append(f"{mgr.name}: structure asked {want}, object is {have}")

        lost = ", ".join(a.name for a in newly)
        for i, mgr in mapping.items():
            members = ", ".join(assignment[mgr.name]) or "none"
            add_alert(mgr, (f"RESTRUCTURE (critic-approved): {lost} was destroyed and the team was reorganized. "
                            f"Your team '{mgr.team_name}' now has: {members}. "
                            f"Rewrite tasks for ALL members."), t)
        status = "applied" if changed else "no_change"
        return self._record(t, status, f"critic approved a new hierarchy after {base['attempts']} attempt(s) "
                            f"(critic_version={base['critic_version']}); " + "; ".join(
                                f"{k}: {', '.join(v)}" for k, v in assignment.items()),
                            assignment=assignment, retired=[m.name for m in retired],
                            type_mismatches=type_note, **base)


def make_llm_proposer(cfg, api_key, log_path):
    """Real proposer: ORCH's generator + critic loop. Output is captured to read the verdict."""
    import contextlib
    import io
    import sys

    from crew_algorithms.wildfire_alg.algorithms.ORCH.utils import (
        _critic_version, generate_team_structure_with_llm)

    class _Tee(io.TextIOBase):
        def __init__(self, real):
            self.real, self.buf = real, io.StringIO()

        def write(self, s):
            self.real.write(s)
            self.buf.write(s)
            return len(s)

        def flush(self):
            self.real.flush()

    def propose(worker_counts, mission_text):
        tee = _Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            structure = generate_team_structure_with_llm(
                worker_counts=worker_counts, mission_description=mission_text,
                api_key=api_key, log_path=log_path, cfg=cfg)
        text = tee.buf.getvalue()
        attempts = len(_re.findall(r"\[TEAM STRUCTURE\] Attempt \d+/\d+", text))
        return structure, ("Critic approved" in text), attempts, _critic_version(cfg)

    return propose
