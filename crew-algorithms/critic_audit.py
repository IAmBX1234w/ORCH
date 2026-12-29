"""Does ORCH's structure critic ever approve a generated hierarchy? Audit every level.

No simulator needed: for each level it runs ORCH's own generator + critic loop (up to 5
attempts) and records, per attempt, whether the critic approved and why not.

    python critic_audit.py                       # every level, one trial each
    python critic_audit.py --levels Scale_Level_Complex Full_Game --repeats 3
    python critic_audit.py --manager-type horizontal

Settings come from a config file (same style as the run scripts) and keys from api_keys.txt:
    python critic_audit.py --config orch_generated.conf

Output: critic_audit/<model>/results.json and a printed table.
"""
import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SKIP = {"VLM_Collection", "Demo_Level"}


def read_conf(path):
    out = {}
    for line in Path(path).read_text().replace("\r", "").splitlines():
        m = re.match(r'^\s*([A-Z_]+)=(.*)$', line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def read_keys(path):
    keys = []
    if Path(path).is_file():
        for line in Path(path).read_text().replace("\r", "").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line not in keys:
                keys.append(line)
    return keys


class Tee(io.TextIOBase):
    """Capture output while still showing it."""
    def __init__(self, real):
        self.real, self.buf = real, io.StringIO()

    def write(self, s):
        self.real.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.real.flush()


def audit_level(level, preset, args, api_key, quiet):
    from crew_algorithms.wildfire_alg.algorithms.ORCH.compare_llm_team_config import MockCfg, get_worker_counts
    from crew_algorithms.wildfire_alg.algorithms.ORCH.utils import (
        generate_mission_description_from_config, generate_team_structure_with_llm)

    preset = dict(preset)
    for spec in args.drop:
        kind, n = spec.split(":")
        key = f"starting_{kind}_agents"
        preset[key] = max(0, preset.get(key, 0) - int(n))
    cfg = MockCfg(preset)
    cfg.envs.llm_model = "custom"
    cfg.envs.llm_url = args.url
    cfg.envs.model_name = args.model
    cfg.envs.manager_type = args.manager_type
    cfg.llms.structure_generator_temperature = 0.0
    cfg.llms.use_structure_critic = True
    cfg.llms.critic_version = args.critic_version
    counts = get_worker_counts(preset)
    if sum(counts.values()) == 0:
        return {"level": level, "worker_counts": counts, "skipped": "no workers"}
    mission = generate_mission_description_from_config(cfg)

    tee = Tee(sys.stdout)
    t0 = time.time()
    error = None
    sink = io.StringIO() if quiet else tee
    try:
        with contextlib.redirect_stdout(sink):
            generate_team_structure_with_llm(worker_counts=counts, mission_description=mission,
                                             api_key=api_key, log_path=str(args.out / "gen_logs" / level),
                                             cfg=cfg)
    except Exception as e:  # keep going on other levels
        error = f"{type(e).__name__}: {e}"
    text = sink.getvalue() if quiet else tee.buf.getvalue()

    verdicts, reasons = [], []
    for line in text.splitlines():
        if "Critic approved" in line:
            verdicts.append(True)
        elif "Critic rejected" in line:
            verdicts.append(False)
        elif line.strip().startswith("Reason:") and len(reasons) < len(verdicts):
            reasons.append(line.strip()[7:].strip()[:400])
    return {"level": level, "worker_counts": counts, "verdicts": verdicts,
            "approved": any(verdicts), "attempts": len(verdicts),
            "first_rejection_reason": reasons[0] if reasons else None,
            "seconds": round(time.time() - t0, 1), "error": error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "orch_generated.conf"))
    ap.add_argument("--levels", nargs="*")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--critic-version", default="original", choices=["original", "capability", "rubric"])
    ap.add_argument("--drop", nargs="*", default=[], metavar="TYPE:N",
                    help="audit the team AFTER losing workers, e.g. --drop helicopter:1")
    ap.add_argument("--manager-type", default="both", choices=["both", "horizontal", "full"])
    ap.add_argument("--model"); ap.add_argument("--url")
    ap.add_argument("--keys-file"); ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    conf = read_conf(args.config) if Path(args.config).is_file() else {}
    args.model = args.model or conf.get("MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    args.url = args.url or conf.get("URL", "https://integrate.api.nvidia.com/v1")
    keys_file = args.keys_file or conf.get("KEYS_FILE", "api_keys.txt")
    keys = read_keys(keys_file if os.path.isabs(keys_file) else ROOT / keys_file)
    if not keys:
        sys.exit(f"No API keys found in {keys_file}")
    os.environ["ORCH_API_KEYS"] = "\n".join(keys)
    os.environ["ORCH_API_KEY"] = keys[0]
    os.environ.setdefault("ORCH_LLM_RPM", conf.get("ORCH_LLM_RPM", "40"))
    if conf.get("GRPC_DNS_RESOLVER"):
        os.environ.setdefault("GRPC_DNS_RESOLVER", conf["GRPC_DNS_RESOLVER"])

    from crew_algorithms.wildfire_alg.config.build_config import create_level_presets
    presets = create_level_presets()
    levels = args.levels or [l for l in presets if l not in SKIP]
    args.out = ROOT / "critic_audit" / args.model.split("/")[-1] / f"manager_{args.manager_type}" / f"critic_{args.critic_version}" / ("drop_" + "_".join(a.replace(":", "") for a in args.drop) if args.drop else "start")
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []

    print(f"Auditing {len(levels)} level(s) x {args.repeats} | model={args.model} | critic={args.critic_version} | keys={len(keys)}")
    for level in levels:
        for r in range(args.repeats):
            print(f"\n=== {level} (trial {r + 1}/{args.repeats}) ===", flush=True)
            res = audit_level(level, presets[level], args, keys[0], args.quiet)
            res["trial"] = r + 1
            results.append(res)
            results_path.write_text(json.dumps(results, indent=2))  # save after every level
            print(f"--> {level}: attempts={res.get('attempts')} approved={res.get('approved')} "
                  f"{res.get('skipped') or res.get('error') or ''}", flush=True)

    print("\n" + "=" * 78 + "\nSUMMARY (this invocation's file, all trials)\n" + "=" * 78)
    by = {}
    for r in results:
        by.setdefault(r["level"], []).append(r)
    for level, rs in by.items():
        rs = [r for r in rs if "skipped" not in r]
        if not rs:
            continue
        ok = sum(1 for r in rs if r.get("approved"))
        first = [(r["verdicts"].index(True) + 1) for r in rs if r.get("approved")]
        workers = {k: v for k, v in rs[0]["worker_counts"].items() if v}
        print(f"{level:45s} approved {ok}/{len(rs)}  attempt# {first}  workers {workers}")
    print(f"\nFull results: {results_path}")


if __name__ == "__main__":
    main()
