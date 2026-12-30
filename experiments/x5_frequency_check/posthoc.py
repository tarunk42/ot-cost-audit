"""Post-hoc follow-ups to X5 (not pre-specified). Run from experiments/ after run_x5.py."""
import contextlib, io, json
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(Path("x5_frequency_check/run_x5.py").read_text().replace("Path(__file__).parent", "Path('x5_frequency_check')"), "x5", "exec"))
bands = (("paraphrase much commoner (gap < -1)", lambda g: g < -1), ("matched (|gap| <= 1)", lambda g: abs(g) <= 1), ("paraphrase much rarer (gap > 1)", lambda g: g > 1))
for nm, R in (("bpe", r_bpe), ("wordnet", r_wn)):
    print("==", nm)
    for label, ok in bands:
        rr = [r for m in ORDER for r in X3[m] if R(r["antonym"]) is not None and R(r["best_synonym"]) is not None and ok(R(r["best_synonym"]) - R(r["antonym"]))]
        print(" X3 pooled", label, "rows", len(rr), "words", len({r["anchor"] for r in rr}), f3(boot(rr, m1)))
    diff = lambda r: float(r["ot"][0] > min(r["ot"][1:])) - float(r["kl"][0] > min(r["kl"][1:]))
    mt, rest = [], []
    for m in ORDER:
        for r in X4[m]:
            f = R(r["antonym"]); ps = [R(p) for p in r["paraphrases"]]
            if f is None or None in ps: continue
            (mt if abs(min(ps) - f) <= 1 else rest).append(r)
    for label, rr in (("matched", mt), ("not matched", rest)):
        print(" X4 pooled OT-KL", label, "rows", len(rr), "words", len({r["anchor"] for r in rr}), f3(boot(rr, diff)))
