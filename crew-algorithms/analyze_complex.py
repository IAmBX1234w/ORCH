"""Compare hierarchy sources on Scale_Level_Complex at step 60.

Arms:
  preset      the 5 existing human-designed runs (199 steps), truncated to step 60
  no-critic   LLM-generated hierarchy, no critic
  critic      LLM-generated hierarchy, ORCH's original critic
  rubric      LLM-generated hierarchy, rubric critic (tracked version)

All metrics come from each run's data.csv at the same timestep, so truncating the preset runs is
valid (the prompts never mention max_steps). Lower is better for burning trees and agents lost;
higher is better for exploration and fires extinguished. No single score is defined for this
level, so all four are reported and nothing is combined.

    python analyze_complex.py            # step 60
    python analyze_complex.py --step 30
"""
import argparse
import csv
import glob
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "crew_algorithms/wildfire_alg/results/logs/ORCH"
METRICS = [("exploration", "higher"), ("fire_extinguished", "higher"),
           ("trees_fire", "lower"), ("agents_destroyed", "lower"), ("cumulative_api_calls", "info")]
ARMS = {
    "preset": ("preset", ["Scale_Level_Complex"]),
    "no-critic": ("llm_generated_no-critic_both", ["Scale_Level_Complex_Short", "Scale_Level_Complex"]),
    "critic": ("llm_generated_critic_both", ["Scale_Level_Complex_Short", "Scale_Level_Complex"]),
    "rubric": ("llm_generated_critic-rubric_both", ["Scale_Level_Complex_Short", "Scale_Level_Complex"]),
}


def load(arm_dir, levels, step):
    rows = []
    for model in RESULTS.glob("*"):
        for level in levels:
            for f in sorted(glob.glob(str(model / arm_dir / level / "*" / "*" / "data.csv"))):
                r = list(csv.DictReader(open(f)))
                if len(r) <= step:
                    continue  # run did not reach the comparison step
                x = r[step]
                rows.append({"seed": Path(f).parents[1].name, "run": Path(f).parent.name,
                             **{k: float(x[k]) for k, _ in METRICS}})
    return rows


def manager_counts(arm_dir_name):
    """Managers created in each generated run, read from the experiment logs."""
    out = {}
    if arm_dir_name == "preset":
        return out
    for f in glob.glob(str(ROOT / "experiment_logs/*/ORCH_*/Scale_Level_Complex_Short/seed*.log")):
        cond = Path(f).parents[1].name
        if arm_dir_name == "llm_generated_no-critic_both" and cond != "ORCH_generated_nocritic":
            continue
        if arm_dir_name == "llm_generated_critic_both" and cond != "ORCH_generated_critic":
            continue
        if arm_dir_name == "llm_generated_critic-rubric_both" and cond != "ORCH_generated_critic_rubric":
            continue
        text = open(f, errors="ignore").read()
        out[Path(f).stem] = len(re.findall(r"Creating (?:Horizontal|Full) Manager agent", text))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=59,
                    help="timestep to compare at; the 60-step runs log timesteps 0..59")
    args = ap.parse_args()
    print(f"Scale_Level_Complex at timestep {args.step}\n")
    summary = {}
    for name, (arm_dir, levels) in ARMS.items():
        rows = load(arm_dir, levels, args.step)
        summary[name] = rows
        print(f"== {name}: {len(rows)} run(s)  [{arm_dir}]")
        for r in rows:
            print("   seed %-5s %s  expl=%6.0f  fire_out=%4.0f  trees_burning=%5.0f  agents_lost=%3.0f  calls=%6.0f" % (
                r["seed"], r["run"], r["exploration"], r["fire_extinguished"], r["trees_fire"],
                r["agents_destroyed"], r["cumulative_api_calls"]))
        mc = manager_counts(arm_dir)
        if mc:
            print("   managers created per seed:", dict(sorted(mc.items())))
    print("\nMeans (n in brackets); sd is the spread between runs, which here is large:")
    print(f"{'arm':10s}" + "".join(f"{m:>26s}" for m, _ in METRICS[:4]))
    for name, rows in summary.items():
        cells = []
        for m, _ in METRICS[:4]:
            v = [r[m] for r in rows]
            cells.append(f"{st.mean(v):9.0f} +/-{st.pstdev(v) if len(v) > 1 else 0:7.0f} [{len(v)}]" if v else "-")
        print(f"{name:10s}" + "".join(f"{c:>26s}" for c in cells))
    print("\nSame-seed pairs only (preset seeds that also have a generated run):")
    seeds = sorted({r["seed"] for rs in summary.values() for r in rs})
    for s in seeds:
        parts = []
        for name, rows in summary.items():
            mine = [r for r in rows if r["seed"] == s]
            if mine:
                parts.append(f"{name}: lost {st.mean(r['agents_destroyed'] for r in mine):.0f}, burning "
                             f"{st.mean(r['trees_fire'] for r in mine):.0f}")
        print(f"  seed {s}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
