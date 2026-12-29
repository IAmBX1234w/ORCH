"""What would the critic approve? Feed it FIXED candidate hierarchies (no generator involved).

Default scenario is the team after the helicopter loss: 10 firefighters + 1 helicopter.

    python critic_probe.py --repeats 5 --critic-version original
    python critic_probe.py --repeats 5 --critic-version capability

Each candidate is judged --repeats times (the critic is an LLM, so verdicts can vary).
Output: printed table + critic_audit/probe_<version>.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def worker(kind, n):
    return {"type": "worker", "worker_type": kind, "count": n}


def mgr(name, kids, mtype="horizontal"):
    return {"type": "manager", "manager_type": mtype, "team_name": name, "children": kids}


def root(kids, mtype="horizontal"):
    return {"root_manager": {"manager_type": mtype, "team_name": "Command", "children": kids}}


def candidates(ff, heli, mt="horizontal"):
    return {
        "flat (root + all workers)": root([worker("helicopter", heli), worker("firefighter", ff)], mt),
        "one team (root > Transport team)": root(
            [mgr("Transport Team", [worker("helicopter", heli), worker("firefighter", ff)], mt)], mt),
        "two teams (heli+half | half)": root([
            mgr("Transport Team A", [worker("helicopter", heli), worker("firefighter", ff // 2)], mt),
            mgr("Ground Team B", [worker("firefighter", ff - ff // 2)], mt)], mt),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--critic-version", default="original", choices=["original", "capability", "rubric"])
    ap.add_argument("--manager-kind", default="horizontal", choices=["horizontal", "full"],
                    help="manager type used inside the candidate hierarchies")
    ap.add_argument("--manager-type", default="both", choices=["both", "horizontal", "full"])
    ap.add_argument("--firefighters", type=int, default=10)
    ap.add_argument("--helicopters", type=int, default=1)
    ap.add_argument("--level", default="Transport_Helicopter_Down_Early")
    ap.add_argument("--config", default=str(ROOT / "orch_generated.conf"))
    args = ap.parse_args()

    from critic_audit import read_conf, read_keys
    conf = read_conf(args.config) if Path(args.config).is_file() else {}
    model = conf.get("MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    url = conf.get("URL", "https://integrate.api.nvidia.com/v1")
    keys = read_keys(ROOT / conf.get("KEYS_FILE", "api_keys.txt"))
    if not keys:
        sys.exit("No API keys found")
    os.environ["ORCH_API_KEYS"] = "\n".join(keys)
    os.environ["ORCH_API_KEY"] = keys[0]
    os.environ.setdefault("ORCH_LLM_RPM", conf.get("ORCH_LLM_RPM", "40"))

    from crew_algorithms.wildfire_alg.algorithms.ORCH.compare_llm_team_config import MockCfg
    from crew_algorithms.wildfire_alg.algorithms.ORCH.utils import (
        critique_team_structure, generate_mission_description_from_config)
    from crew_algorithms.wildfire_alg.config.build_config import create_level_presets

    preset = dict(create_level_presets()[args.level])
    preset["starting_firefighter_agents"] = args.firefighters
    preset["starting_helicopter_agents"] = args.helicopters
    cfg = MockCfg(preset)
    cfg.envs.llm_model, cfg.envs.llm_url, cfg.envs.model_name = "custom", url, model
    cfg.envs.manager_type = args.manager_type
    cfg.llms.critic_version = args.critic_version
    counts = {"firefighter": args.firefighters, "bulldozer": 0, "drone": 0, "helicopter": args.helicopters}
    mission = generate_mission_description_from_config(cfg)

    out, results = {}, []
    for name, structure in candidates(args.firefighters, args.helicopters, args.manager_kind).items():
        approved, reasons = 0, []
        for i in range(args.repeats):
            critique, log = critique_team_structure(structure, counts, mission, keys[0], cfg)
            approved += bool(critique.approved)
            reasons.append({"approved": bool(critique.approved), "explanation": critique.explanation,
                            "score": log.get("score"), "rubric": log.get("rubric"), "scores": log.get("scores")})
            print(f"  {name}: trial {i + 1} approved={critique.approved} score={log.get('score')}", flush=True)
        out[name] = {"approved": approved, "of": args.repeats, "trials": reasons}
        results.append((name, approved))

    print("\n" + "=" * 70 + f"\nCRITIC PROBE  version={args.critic_version}  managers={args.manager_kind}  team={counts}\n" + "=" * 70)
    for name, approved in results:
        scores = [x["score"] for x in out[name]["trials"] if x.get("score") is not None]
        extra = f"  mean score {sum(scores) / len(scores):.2f}" if scores else ""
        print(f"{name:40s} approved {approved}/{args.repeats}{extra}")
        sample = next((t["explanation"] for t in out[name]["trials"] if not t["approved"]), None)
        if sample:
            print(f"    e.g. rejected: {sample[:220]}")
    dest = ROOT / "critic_audit" / f"probe_{args.critic_version}_{args.manager_kind}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {dest}")


if __name__ == "__main__":
    main()
