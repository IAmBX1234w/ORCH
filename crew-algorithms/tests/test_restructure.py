import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

# Load restructure.py by path: it has no simulator or LLM imports.
_PATH = (Path(__file__).resolve().parents[1]
         / "crew_algorithms/wildfire_alg/algorithms/ORCH/restructure.py")
_spec = importlib.util.spec_from_file_location("restructure_under_test", _PATH)
restructure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(restructure)


def worker(i, kind):
    return SimpleNamespace(id=i, name=f"AGENT_{i}", type=kind, alive=True, parent=None,
                           children=[], team_name="NULL")


def manager(i, team):
    return SimpleNamespace(id=i, name=f"AGENT_{i}", type=-1, alive=True, parent=None,
                           children=[], team_name=team, retired=False)


def build(teams, workers_per_team):
    """teams: {manager_id: [worker ids]}; returns (agents, graph) like __main__.py builds them."""
    n_workers = sum(len(v) for v in teams.values())
    kinds = {}
    for mid, members in teams.items():
        for w, kind in members:
            kinds[w] = kind
    agents = [worker(i, kinds[i]) for i in range(1, n_workers + 1)]
    mgrs = {mid: manager(mid, f"Team {mid}") for mid in teams}
    root = manager(max(teams) + 1, "Command")
    agents += [mgrs[m] for m in sorted(mgrs)] + [root]
    graph = [[0] * len(agents) for _ in agents]

    def link(parent, child):
        parent.children.append(child)
        child.parent = parent
        graph[parent.id - 1][child.id - 1] = 1

    for mid, members in teams.items():
        for w, _ in members:
            link(mgrs[mid], agents[w - 1])
        link(root, mgrs[mid])
    return agents, graph, mgrs, root


def helicopter_down_layout():
    # Mirrors the Transport_Helicopter_Down preset: two teams of 5 firefighters + 1 helicopter.
    return build({
        13: [(i, 0) for i in range(1, 6)] + [(11, 3)],
        14: [(i, 0) for i in range(6, 11)] + [(12, 3)],
    }, 6)


def visit_order(graph):
    """Same bottom-up scheduling as async_status_phase; returns agents visited."""
    out_degree = [sum(row) for row in graph]
    ready = [i for i in range(len(graph)) if out_degree[i] == 0]
    seen = []
    while ready:
        seen.extend(ready)
        nxt = []
        for i in ready:
            for p, row in enumerate(graph):
                if row[i] == 1:
                    out_degree[p] -= 1
                    if out_degree[p] == 0:
                        nxt.append(p)
        ready = nxt
    return seen


class StrandedCarrierTests(unittest.TestCase):
    def test_no_change_while_carriers_alive(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        self.assertEqual(r.step(0), [])
        self.assertFalse(mgrs[13].retired)

    def test_merges_stranded_team_into_donor(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        logged = []
        r = restructure.StrandedCarrierRestructurer(agents, graph, log=lambda t, e: logged.append((t, e)))
        agents[10].alive = False  # helicopter 11 destroyed
        events = r.step(5)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["stranded"], "AGENT_13")
        self.assertEqual(events[0]["donor"], "AGENT_14")
        donor_kids = {c.id for c in mgrs[14].children}
        self.assertEqual(donor_kids, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12})
        self.assertTrue(all(agents[i - 1].parent is mgrs[14] for i in range(1, 6)))
        self.assertTrue(mgrs[13].retired)
        self.assertIsNone(mgrs[13].parent)
        self.assertEqual([c.id for c in root.children], [14])
        # graph edited in place
        # only the destroyed helicopter stays behind with the retired manager
        self.assertEqual([i for i, v in enumerate(graph[13 - 1]) if v], [10])
        self.assertEqual(graph[root.id - 1][13 - 1], 0)
        self.assertEqual(sum(graph[14 - 1]), 11)
        # donor and root are told; logging callback was used
        self.assertTrue(restructure.current_alerts(mgrs[14], 5))
        self.assertTrue(restructure.current_alerts(root, 6))
        self.assertEqual(len(logged), 1)

    def test_fires_once_and_alerts_expire(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        agents[10].alive = False
        r.step(5)
        self.assertEqual(r.step(6), [])
        self.assertEqual(len(r.events), 1)
        self.assertTrue(restructure.current_alerts(mgrs[14], 5 + restructure.ALERT_TTL_STEPS))
        self.assertEqual(restructure.current_alerts(mgrs[14], 5 + restructure.ALERT_TTL_STEPS + 1), [])

    def test_scheduler_still_visits_every_agent_once(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        agents[10].alive = False
        r.step(5)
        order = visit_order(graph)
        self.assertEqual(sorted(order), list(range(len(agents))))

    def test_no_donor_is_reported_once_and_changes_nothing(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        agents[10].alive = False
        agents[11].alive = False  # both helicopters gone
        first = r.step(5)
        self.assertEqual([e["action"] for e in first], ["no_donor", "no_donor"])
        self.assertEqual(r.step(6), [])
        self.assertFalse(mgrs[13].retired)
        self.assertEqual(len(mgrs[13].children), 6)

    def test_teams_that_never_had_a_carrier_are_inert(self):
        # Scale_Level_Complex style: ground squads and an all-helicopter squad.
        agents, graph, mgrs, root = build({
            6: [(i, 0) for i in range(1, 4)],
            7: [(4, 3), (5, 3)],
        }, 5)
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        for a in agents[:3]:
            a.alive = False  # whole ground squad dies
        self.assertEqual(r.step(10), [])
        self.assertFalse(mgrs[6].retired)

    def test_stranded_team_without_living_passengers_is_left_alone(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        for i in list(range(1, 6)) + [11]:
            agents[i - 1].alive = False
        self.assertEqual(r.step(5), [])

    def test_dead_workers_stay_behind_and_living_ones_move(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        agents[10].alive = False   # helicopter
        agents[2].alive = False    # firefighter 3 is dead too
        r.step(5)
        donor_kids = {c.id for c in mgrs[14].children}
        self.assertNotIn(3, donor_kids)
        self.assertTrue({1, 2, 4, 5} <= donor_kids)


def flat_structure(n_ff, n_heli):
    kids = []
    if n_heli:
        kids.append({"type": "worker", "worker_type": "helicopter", "count": n_heli})
    if n_ff:
        kids.append({"type": "worker", "worker_type": "firefighter", "count": n_ff})
    return {"root_manager": {"manager_type": "horizontal", "team_name": "Command", "children": kids}}


def one_team_structure(n_ff, n_heli):
    return {"root_manager": {"manager_type": "horizontal", "team_name": "Command", "children": [
        {"type": "manager", "manager_type": "horizontal", "team_name": "Transport",
         "children": [{"type": "worker", "worker_type": "helicopter", "count": n_heli},
                      {"type": "worker", "worker_type": "firefighter", "count": n_ff}]}]}}


class CriticRestructurerTests(unittest.TestCase):
    def setUp(self):
        self.agents, self.graph, self.mgrs, self.root = helicopter_down_layout()
        self.root.leader = True
        self.calls = []

    def make(self, structure, approved=True, attempts=2):
        def propose(counts, mission):
            self.calls.append((counts, mission))
            return structure, approved, attempts, "original"
        return restructure.CriticRestructurer(self.agents, self.graph, propose, mission_text="MISSION")

    def test_nothing_happens_without_a_loss(self):
        r = self.make(one_team_structure(10, 1))
        self.assertEqual(r.step(3), [])
        self.assertEqual(self.calls, [])

    def test_rejected_proposal_changes_nothing(self):
        r = self.make(one_team_structure(10, 1), approved=False, attempts=5)
        self.agents[10].alive = False
        ev = r.step(4)
        self.assertEqual(ev[0]["action"], "rejected")
        self.assertFalse(self.mgrs[13].retired)
        self.assertEqual(len(self.mgrs[13].children), 6)
        self.assertEqual(self.calls[0][0]["helicopter"], 1)
        self.assertIn("AGENT_11", self.calls[0][1])
        self.assertFalse(restructure.current_alerts(self.mgrs[14], 4))

    def test_approved_one_team_structure_is_applied(self):
        r = self.make(one_team_structure(10, 1))
        self.agents[10].alive = False
        ev = r.step(4)
        self.assertEqual(ev[0]["action"], "applied")
        self.assertEqual(len(ev[0]["retired"]), 1)  # one of the two team managers is not needed
        used = [m for m in (self.mgrs[13], self.mgrs[14]) if not m.retired]
        self.assertEqual(len(used), 1)
        team = used[0]
        self.assertEqual(len([c for c in team.children if c.type in (0, 3) and c.alive]), 11)
        self.assertEqual([c.id for c in self.root.children], [team.id])
        self.assertEqual(sorted(visit_order(self.graph)), list(range(len(self.agents))))
        self.assertTrue(restructure.current_alerts(team, 4))
        self.assertIn("Rewrite tasks", restructure.current_alerts(team, 4)[0])

    def test_flat_structure_retires_both_team_managers(self):
        r = self.make(flat_structure(10, 1))
        self.agents[10].alive = False
        ev = r.step(4)
        self.assertEqual(ev[0]["action"], "applied")
        self.assertTrue(self.mgrs[13].retired and self.mgrs[14].retired)
        living_children = [c for c in self.root.children if c.type in (0, 3)]
        self.assertEqual(len(living_children), 11)
        self.assertEqual(sorted(visit_order(self.graph)), list(range(len(self.agents))))

    def test_structure_needing_too_many_managers_is_refused(self):
        s = {"root_manager": {"manager_type": "horizontal", "team_name": "C", "children": [
            {"type": "manager", "manager_type": "horizontal", "team_name": f"T{i}",
             "children": [{"type": "worker", "worker_type": "firefighter", "count": 2}]} for i in range(3)]
            + [{"type": "worker", "worker_type": "helicopter", "count": 1}]}}
        s["root_manager"]["children"][0]["children"][0]["count"] = 4  # 4+2+2 = 8 ... fix to 10
        s["root_manager"]["children"][1]["children"][0]["count"] = 3
        s["root_manager"]["children"][2]["children"][0]["count"] = 3
        r = self.make(s)
        self.agents[10].alive = False
        ev = r.step(4)
        self.assertEqual(ev[0]["action"], "refused")
        self.assertFalse(self.mgrs[13].retired or self.mgrs[14].retired)

    def test_wrong_counts_are_refused(self):
        r = self.make(flat_structure(9, 1))
        self.agents[10].alive = False
        self.assertEqual(r.step(4)[0]["action"], "refused")

    def test_proposer_error_is_logged_not_raised(self):
        def boom(counts, mission):
            raise RuntimeError("api down")
        r = restructure.CriticRestructurer(self.agents, self.graph, boom)
        self.agents[10].alive = False
        self.assertEqual(r.step(4)[0]["action"], "error")

    def test_each_loss_is_handled_once(self):
        r = self.make(flat_structure(10, 1))
        self.agents[10].alive = False
        r.step(4)
        self.assertEqual(r.step(5), [])
        self.assertEqual(len(self.calls), 1)
        self.agents[0].alive = False  # a firefighter dies later: new proposal
        self.assertEqual(len(r.step(6)), 1)
        self.assertEqual(len(self.calls), 2)

    def test_unapproved_proposal_is_applied_only_when_asked(self):
        def propose(counts, mission):
            return flat_structure(10, 1), False, 5, "original"
        r = restructure.CriticRestructurer(self.agents, self.graph, propose, apply_unapproved=True)
        self.agents[10].alive = False
        ev = r.step(4)
        self.assertEqual(ev[0]["action"], "applied_unapproved")
        self.assertFalse(ev[0]["approved"])
        self.assertTrue(self.mgrs[13].retired and self.mgrs[14].retired)

    def test_unapproved_and_unappliable_is_still_refused(self):
        def propose(counts, mission):
            return flat_structure(10, 2), False, 5, "original"  # asks for 2 helicopters, 1 alive
        r = restructure.CriticRestructurer(self.agents, self.graph, propose, apply_unapproved=True)
        self.agents[10].alive = False
        self.assertEqual(r.step(4)[0]["action"], "refused")
        self.assertFalse(self.mgrs[13].retired)

    def test_dead_worker_edge_is_kept(self):
        r = self.make(flat_structure(10, 1))
        self.agents[10].alive = False
        r.step(4)
        self.assertEqual(self.graph[13 - 1][11 - 1], 1)  # dead helicopter stays with its old manager


def four_team_layout():
    # 20 firefighters + 4 helicopters (ids 21-24), four teams of 5 + 1 (managers 25-28), command 29
    return build({
        25: [(i, 0) for i in range(1, 6)] + [(21, 3)],
        26: [(i, 0) for i in range(6, 11)] + [(22, 3)],
        27: [(i, 0) for i in range(11, 16)] + [(23, 3)],
        28: [(i, 0) for i in range(16, 21)] + [(24, 3)],
    }, 6)


class BalancedCarrierTests(unittest.TestCase):
    def test_naive_rule_piles_both_stranded_teams_onto_one_donor(self):
        agents, graph, mgrs, root = four_team_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph)
        agents[20].alive = False; agents[21].alive = False   # helicopters 21 and 22 destroyed
        r.step(3)
        sizes = sorted(len([c for c in mgrs[m].children if c.type == 0]) for m in (27, 28))
        self.assertEqual(sizes, [5, 15])

    def test_balanced_rule_splits_over_both_donors(self):
        agents, graph, mgrs, root = four_team_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph, balanced=True)
        agents[20].alive = False; agents[21].alive = False
        events = r.step(3)
        self.assertEqual([e["action"] for e in events], ["merge_balanced", "merge_balanced"])
        sizes = sorted(len([c for c in mgrs[m].children if c.type == 0 and c.alive]) for m in (27, 28))
        self.assertEqual(sizes, [10, 10])
        self.assertTrue(mgrs[25].retired and mgrs[26].retired)
        self.assertEqual(sorted(c.id for c in root.children), [27, 28])
        self.assertEqual(sorted(visit_order(graph)), list(range(len(agents))))
        for m in (27, 28):
            self.assertTrue(restructure.current_alerts(mgrs[m], 3))

    def test_balanced_with_unequal_carriers_gives_more_to_the_bigger_fleet(self):
        agents, graph, mgrs, root = build({
            13: [(i, 0) for i in range(1, 6)] + [(16, 3)],
            14: [(i, 0) for i in range(6, 11)] + [(17, 3), (18, 3)],
            15: [(i, 0) for i in range(11, 16)] + [(19, 3)],
        }, 6)
        r = restructure.StrandedCarrierRestructurer(agents, graph, balanced=True)
        agents[15].alive = False   # helicopter 16
        r.step(2)
        n14 = len([c for c in mgrs[14].children if c.type == 0])
        n15 = len([c for c in mgrs[15].children if c.type == 0])
        self.assertGreater(n14, n15)   # team 14 has two helicopters
        self.assertEqual(n14 + n15, 15)

    def test_balanced_no_donor_still_reported(self):
        agents, graph, mgrs, root = helicopter_down_layout()
        r = restructure.StrandedCarrierRestructurer(agents, graph, balanced=True)
        agents[10].alive = False; agents[11].alive = False
        self.assertEqual([e["action"] for e in r.step(5)], ["no_donor", "no_donor"])


if __name__ == "__main__":
    unittest.main()
