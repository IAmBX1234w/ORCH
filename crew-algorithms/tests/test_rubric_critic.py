import importlib.util
import json
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "crew_algorithms/wildfire_alg/algorithms/ORCH/rubric_critic.py"
_spec = importlib.util.spec_from_file_location("rubric_under_test", _PATH)
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


def flat():
    return {"root_manager": {"manager_type": "horizontal", "team_name": "C", "children": [
        {"type": "worker", "worker_type": "helicopter", "count": 1},
        {"type": "worker", "worker_type": "firefighter", "count": 10}]}}


class FakeLLM:
    def __init__(self, scores):
        self.scores, self.rubric_calls, self.score_calls = scores, 0, 0

    def __call__(self, system, user, kind):
        if kind == "rubric":
            self.rubric_calls += 1
            return json.dumps({"criteria": [{"criterion": "A", "weight": 2}, {"criterion": "B", "weight": 1},
                                            {"criterion": "C", "weight": 1}]})
        s = self.scores[min(self.score_calls, len(self.scores) - 1)]
        self.score_calls += 1
        return json.dumps({"scores": [{"index": i, "score": v, "reason": f"r{i}"} for i, v in enumerate(s)]})


class RubricTests(unittest.TestCase):
    def setUp(self):
        rc._RUBRIC_CACHE.clear()

    def run_one(self, llm, structure=None, threshold=0.75):
        return rc.rubric_critique(structure or flat(), "mission m", "10 firefighters, 1 helicopter", "caps", "mgrs",
                                  llm, threshold)

    def test_weights_are_normalised(self):
        crit, _ = rc.make_rubric("m", "w", "c", "t", FakeLLM([[1, 1, 1]]))
        self.assertAlmostEqual(sum(c["weight"] for c in crit), 1.0, places=3)
        self.assertAlmostEqual(crit[0]["weight"], 0.5)

    def test_weighted_score_and_approval(self):
        r = self.run_one(FakeLLM([[1.0, 1.0, 0.0]]))   # 0.5 + 0.25 + 0 = 0.75
        self.assertAlmostEqual(r["score"], 0.75)
        self.assertTrue(r["approved"])

    def test_low_score_is_rejected_with_weakest_criteria_named(self):
        r = self.run_one(FakeLLM([[0.0, 1.0, 1.0]]))   # 0 + .25 + .25 = 0.5
        self.assertFalse(r["approved"])
        self.assertIn("A", r["suggestions"])

    def test_rubric_is_generated_once_per_task(self):
        llm = FakeLLM([[1, 1, 1]])
        self.run_one(llm); self.run_one(llm); self.run_one(llm)
        self.assertEqual(llm.rubric_calls, 1)
        self.assertEqual(llm.score_calls, 3)

    def test_scores_are_clamped(self):
        r = self.run_one(FakeLLM([[5, -2, 1]]))
        self.assertAlmostEqual(r["score"], 0.75)

    def test_rule_violations_reject_without_calling_the_llm(self):
        bad = {"root_manager": {"manager_type": "horizontal", "team_name": "C", "children": [
            {"type": "manager", "manager_type": "horizontal", "team_name": "Empty", "children": []}]}}
        llm = FakeLLM([[1, 1, 1]])
        r = self.run_one(llm, bad)
        self.assertFalse(r["approved"])
        self.assertEqual((llm.rubric_calls, llm.score_calls), (0, 0))
        self.assertIn("no children", r["explanation"])

    def test_same_rubric_gives_comparable_scores_across_candidates(self):
        llm = FakeLLM([[1, 1, 1], [0.5, 0.5, 0.5]])
        a = self.run_one(llm)["score"]; b = self.run_one(llm)["score"]
        self.assertGreater(a, b)
        self.assertEqual(llm.rubric_calls, 1)


if __name__ == "__main__":
    unittest.main()
