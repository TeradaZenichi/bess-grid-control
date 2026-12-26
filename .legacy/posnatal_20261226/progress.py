"""Validation curve of each run: python .legacy/posnatal_20261226/progress.py <job> ..."""
import glob, json, sys
for name in sys.argv[1:]:
    folder = sorted(glob.glob(f"results/switzerland_5bus_v3/*/*/*posnatal_2026*_{name}/**/seed_*", recursive=True))
    folder = [f for f in folder if "short_" not in f][-1]
    train = [json.loads(l) for l in open(f"{folder}/training.jsonl")]
    seen, cells = set(), []
    try:
        for l in open(f"{folder}/validation.jsonl"):
            r = json.loads(l)
            if r["score"] not in seen:
                seen.add(r["score"]); cells.append(f"{r['training_steps'] // 1000}k {r['score']:.4f}" + (f" soc {sum(m['soc_final'] for m in r['monthly']) / len(r['monthly']):.2f}"))
    except FileNotFoundError: pass
    last = train[-1]
    print(name, "| episodes", len(train), "steps", last["total_steps"], "|", "; ".join(cells))
    print("   ", {k: round(v, 5) for k, v in last.items() if k.startswith("mean_") and v is not None})
