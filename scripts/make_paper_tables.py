"""Write the paper's tables into paper/neurips_2026.tex and check the numbers in its hand-written text.

Usage: python scripts/make_paper_tables.py

Every table is rebuilt from the result files and written between the lines
    %% BEGIN GENERATED: <NAME>
    %% END GENERATED: <NAME>
so no number in a table is typed by hand. Afterwards the script
  1. lists each number in the hand-written text (Sections "Data and problem formulation" to "Results" and the
     appendix) that does not match a value in the result files at the precision written, for manual review;
  2. checks that braces and \\begin/\\end environments balance, since the paper is compiled on Overleaf.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402

TEX = Path("paper/neurips_2026.tex")
F, D, A = Path("results/final"), Path("results/dev"), Path("results/air_quality")
COND = {"abrupt": "Abrupt", "gradual": "Gradual", "none": "No shift"}
MODEL_ROWS = [("Ridge AR", ""), ("State-space", "ss_")]
POLICY_NAME = {"frozen": "Frozen", "periodic": "Periodic", "cusum": "CUSUM"}
GENERATED_NUMBERS = []                         # every number written into a table (added to the check pool)


# ------------------------------------------------------------------ formatting helpers
def f(x, nd=3, sign=False):
    """LaTeX text number: math minus, optional explicit plus, never a negative zero."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if np.isinf(x):
        return "never"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
    GENERATED_NUMBERS.append(s.lstrip("+-"))
    return s.replace("-", "$-$").replace("+", "$+$")


def ci(lo, hi, nd=3):
    return f"[{f(lo, nd)}, {f(hi, nd)}]"


def count(n, d):
    GENERATED_NUMBERS.extend([str(int(n)), str(int(d))])
    return f"{int(n)}/{int(d)}"


def table(caption, label, colspec, header, rows, size="small", tabcolsep=None, placement="t"):
    sep = f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n  " if tabcolsep else ""
    body = "\n".join(rows)
    return (f"\\begin{{table}}[{placement}]\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n  \\centering\n  \\{size}\n  "
            f"{sep}\\begin{{tabular}}{{{colspec}}}\n    \\toprule\n{header}\n    \\midrule\n{body}\n    \\bottomrule\n"
            f"  \\end{{tabular}}\n\\end{{table}}")


# ------------------------------------------------------------------ data
summ = pd.read_csv(F / "summary.csv")
per = pd.read_csv(F / "per_seed_metrics.csv")
pair = pd.read_csv(F / "paired_differences.csv")
rec = pd.read_csv(F / "recovery_summary.csv")
recp = pd.read_csv(F / "recovery_paired.csv")
dev_pair = pd.read_csv(D / "paired_differences.csv")
aq = pd.read_csv(A / "test_summary.csv").set_index("policy")
aqp = pd.read_csv(A / "test_paired.csv")
aq_grid = pd.read_csv(A / "dev_policy_grid.csv")
aq_params = json.loads((A / "aq_selected_params.json").read_text())
cfg_final = json.loads((F / "config.json").read_text())
N_SEEDS = len(cfg_final["seeds"])
BUDGET = cfg_final["params"]["cusum_budget"]


def S(cond, pol, metric, field="mean"):
    r = summ[(summ.condition == cond) & (summ.policy == pol) & (summ.metric == metric)]
    return float(r[field].iloc[0])


def refits(cond, pol, src=per):
    v = src[(src.condition == cond) & (src.policy == pol)].n_refits
    s = f"{v.mean():.0f}" if v.min() == v.max() else f"{v.mean():.1f}"
    GENERATED_NUMBERS.append(s)
    return s


def P(cond, pol, ref, metric, src=pair):
    return src[(src.condition == cond) & (src.policy == pol) & (src.reference == ref) & (src.metric == metric)].iloc[0]


def R(pol, factor):
    return rec[(rec.policy == pol) & np.isclose(rec.factor, factor) & (rec.condition == "abrupt")].iloc[0]


# ------------------------------------------------------------------ main-text tables
def tab_sim_means():
    rows, halfwidths, censored_note = [], [], ""
    lines = [("Ridge AR", "frozen"), ("", "periodic"), ("", "cusum"), ("State-space", "ss_frozen"), ("", "ss_periodic"),
             ("", "ss_cusum"), ("Naive", "persistence")]
    for i, (model, pol) in enumerate(lines):
        base = pol.replace("ss_", "")
        name = POLICY_NAME.get(base, "--")
        cells = []
        for cond in ("abrupt", "gradual", "none"):
            cells.append(refits(cond, pol))
            cells.append(f(S(cond, pol, "overall_mae")))
            halfwidths.append((S(cond, pol, "overall_mae", "ci_high") - S(cond, pol, "overall_mae", "ci_low")) / 2)
            if cond != "none":
                cells.append(f(S(cond, pol, "post_change_mae")))
                halfwidths.append((S(cond, pol, "post_change_mae", "ci_high") - S(cond, pol, "post_change_mae", "ci_low")) / 2)
            if cond == "abrupt":
                if pol == "persistence":
                    cells.append("--")
                else:
                    r = R(pol, C.RECOVERY_FACTOR)
                    mark = "$^{\\dagger}$" if r.n_censored > 0 else ""
                    cells.append(f(r.median_hours, 0) + mark)
                    if r.n_censored > 0:
                        censored_note += f" $^{{\\dagger}}$Never recovered in {count(r.n_censored, r.n_seeds)} seeds."
        if i in (3, 6):
            rows.append("    \\addlinespace")
        rows.append(f"    {model} & {name} & " + " & ".join(cells) + " \\\\")
    hw = np.ceil(max(halfwidths) * 1000) / 1000
    header = ("     & & \\multicolumn{4}{c}{Abrupt shift} & \\multicolumn{3}{c}{Gradual shift} & \\multicolumn{2}{c}{No shift} \\\\\n"
              "    \\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-11}\n"
              "    Model & Policy & Refits & Overall & Post-change & Recovery & Refits & Overall & Post-change & Refits & Overall \\\\\n"
              "     & & & MAE & MAE & (h) & & MAE & MAE & & MAE \\\\")
    caption = (f"\\textbf{{Means over the {N_SEEDS} test seeds for all three simulated series.}} "
               f"\\emph{{Recovery}}: median recovery time in hours (\\emph{{abrupt}} series). All 95\\% intervals lie within $\\pm${f(hw)} of the mean. Paired comparisons are in "
               f"Table~\\ref{{tab:paired}} (Appendix~\\ref{{app:sim}})." + censored_note)
    return table(caption, "tab:sim", "@{}llrrrrrrrrr@{}", header, rows, size="footnotesize", tabcolsep="3.6pt", placement="htbp")


def tab_sim_paired():
    rows = []
    for j, (model, pre) in enumerate(MODEL_ROWS):
        if j:
            rows.append("    \\addlinespace")
        for i, cond in enumerate(("abrupt", "gradual", "none")):
            cells = []
            for metric in ("overall_mae", "post_change_mae"):
                r = P(cond, f"{pre}cusum", f"{pre}periodic", metric)
                cells += [f"{f(r.mean_diff, sign=True)} {ci(r.ci_low, r.ci_high)}", count(round(r.share_seeds_better * r.n_seeds), r.n_seeds)]
            if cond == "abrupt":
                q = recp[(recp.policy == f"{pre}cusum") & (recp.reference == f"{pre}periodic") & np.isclose(recp.factor, C.RECOVERY_FACTOR)].iloc[0]
                GENERATED_NUMBERS.extend([str(q.n_earlier), str(q.n_tied), str(q.n_later)])
                cells.append(f"{q.n_earlier}/{q.n_tied}/{q.n_later}")
            else:
                cells.append("--")
            rows.append(f"    {model if i == 0 else ''} & {COND[cond]} & " + " & ".join(cells) + " \\\\")
    header = ("     & & \\multicolumn{2}{c}{Overall MAE} & \\multicolumn{2}{c}{Post-change MAE} & Recovery \\\\\n"
              "    \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
              "    Model & Series & Difference [95\\% CI] & Better & Difference [95\\% CI] & Better & E/T/L \\\\")
    caption = (f"\\textbf{{\\emph{{CUSUM}} minus \\emph{{periodic}} on the {N_SEEDS} test seeds.}} Negative differences "
               "favor \\emph{CUSUM}. \\emph{Better}: seeds in which \\emph{CUSUM} has the lower MAE. \\emph{E/T/L}: seeds in "
               "which \\emph{CUSUM} recovers earlier than, at the same hour as, or later than \\emph{periodic}.")
    return table(caption, "tab:paired", "@{}llrrrrc@{}", header, rows, size="footnotesize", tabcolsep="4pt", placement="htbp")


def tab_aq_test():
    rows = []
    lines = [("Ridge AR", "frozen"), ("", "periodic"), ("", "cusum"), ("State-space", "ss_frozen"), ("", "ss_periodic"),
             ("", "ss_cusum"), ("Naive", "persistence"), ("Seasonal naive", "seasonal_naive")]
    for i, (model, pol) in enumerate(lines):
        r = aq.loc[pol]
        base = pol.replace("ss_", "")
        name = POLICY_NAME.get(base, "--")
        GENERATED_NUMBERS.append(str(int(r.n_refits)))
        skill = "--" if pol == "persistence" else f"{f(r.skill_vs_persistence)} {ci(r.skill_vs_persistence_lo, r.skill_vs_persistence_hi)}"
        if i in (3, 6):
            rows.append("    \\addlinespace")
        rows.append(f"    {model} & {name} & {int(r.n_refits)} & {f(r.mae, 1)} {ci(r.mae_lo, r.mae_hi, 1)} & {skill} \\\\")
    header = "    Model & Policy & Refits & MAE [95\\% CI] & Skill vs naive [95\\% CI] \\\\"
    n_scored = int(aq.n_scored.iloc[0])
    GENERATED_NUMBERS.append(str(n_scored))
    caption = ("\\textbf{Air Quality test period.} MAE in sensor units and skill relative to the naive forecast, with "
               "95\\% intervals.")
    return table(caption, "tab:aq", "@{}llrcc@{}", header, rows, size="small", tabcolsep="5pt", placement="htbp")


# ------------------------------------------------------------------ appendix tables


def tab_app_paired_extra():
    comps = [("periodic", "frozen", "Periodic $-$ frozen, ridge AR"),
             ("ss_periodic", "ss_frozen", "Periodic $-$ frozen, state-space"),
             ("ss_frozen", "frozen", "State-space $-$ ridge AR, both frozen"),
             ("ss_cusum", "cusum", "State-space $-$ ridge AR, both CUSUM")]
    rows = []
    for j, (pol, ref, text) in enumerate(comps):
        if j:
            rows.append("    \\addlinespace")
        for i, cond in enumerate(("abrupt", "gradual", "none")):
            cells = []
            for metric in ("overall_mae", "post_change_mae"):
                r = P(cond, pol, ref, metric)
                cells += [f"{f(r.mean_diff, sign=True)} {ci(r.ci_low, r.ci_high)}", count(round(r.share_seeds_better * r.n_seeds), r.n_seeds)]
            rows.append(f"    {text if i == 0 else ''} & {COND[cond]} & " + " & ".join(cells) + " \\\\")
    header = ("     & & \\multicolumn{2}{c}{Overall MAE} & \\multicolumn{2}{c}{Post-change MAE} \\\\\n"
              "    \\cmidrule(lr){3-4}\\cmidrule(l){5-6}\n"
              "    Comparison & Series & Difference [95\\% CI] & Better & Difference [95\\% CI] & Better \\\\")
    caption = (f"\\textbf{{Other paired comparisons on the {N_SEEDS} test seeds.}} First minus second, so negative "
               "differences favor the first. \\emph{Better}: seeds in which the first has the lower MAE.")
    return table(caption, "tab:pairedextra", "@{}llrrrr@{}", header, rows, size="footnotesize", tabcolsep="4pt", placement="htbp")






def tab_app_grid_sim():
    rows = []
    for j, (model, pre) in enumerate(MODEL_ROWS):
        g = pd.read_csv(D / f"{pre}cusum_selection_summary.csv")
        if j:
            rows.append("    \\addlinespace")
        rows.append(f"    \\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{model}}}}} \\\\")
        for _, r in g.iterrows():
            if np.isnan(r["rank"]):
                label = "Periodic (reference)"
                kh = "-- & --"
            else:
                label = f"{int(r['rank'])}" + (" (selected)" if r["rank"] == 1 else "")
                kh = f"{f(r.k, 2)} & {f(r.h, 0)}"
            rows.append(f"    {label} & {kh} & {f(r.criterion, 4)} & {f(r.mean_refits, 2)} & "
                        f"{f(r.refits_pre_change_abrupt, 2)} \\\\")
    header = "    Rank & $k$ & $h$ & Overall MAE & Mean refits & Refits before change \\\\"
    caption = ("\\textbf{CUSUM settings ranked on the development seeds.} \\emph{Overall MAE}: averaged over the "
               "\\emph{abrupt}, \\emph{gradual} and \\emph{no shift} series. \\emph{Refits before change}: mean refits "
               "during hours 1000--1199, when no refit was needed.")
    return table(caption, "tab:gridsim", "@{}lrrrrr@{}", header, rows, size="footnotesize", tabcolsep="5pt", placement="htbp")


def tab_app_grid_aq():
    rows = []
    for j, (model, pre) in enumerate(MODEL_ROWS):
        mdl = "ridge" if pre == "" else "ss"
        g = aq_grid[aq_grid.model == mdl].sort_values(["val_mae", "n_refits"])
        if j:
            rows.append("    \\addlinespace")
        rows.append(f"    \\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{model}}}}} \\\\")
        for _, r in g.iterrows():
            base = r.policy.replace("ss_", "")
            sel = base == "cusum" and r.k == aq_params[f"{pre}k"] and r.h == aq_params[f"{pre}h"]
            name = POLICY_NAME[base] + (" (selected)" if sel else "")
            kh = f"{f(r.k, 2)} & {f(r.h, 0)}" if base == "cusum" else "-- & --"
            GENERATED_NUMBERS.append(str(int(r.n_refits)))
            rows.append(f"    {name} & {kh} & {f(r.val_mae, 2)} & {int(r.n_refits)} \\\\")
    rows.append("    \\addlinespace")
    for ref, name in (("persistence", "Naive"), ("seasonal_naive", "Seasonal naive")):
        r = aq_grid[aq_grid.policy == ref].iloc[0]
        rows.append(f"    {name} & -- & -- & {f(r.val_mae, 2)} & 0 \\\\")
    header = "    Policy & $k$ & $h$ & Validation MAE & Refits \\\\"
    caption = ("\\textbf{Policies and CUSUM settings on the Air Quality validation period.} Validation MAE in "
               f"sensor units and refits used, with a budget of {aq_params['budget']} refits.")
    return table(caption, "tab:gridaq", "@{}lrrrr@{}", header, rows, size="footnotesize", tabcolsep="6pt", placement="htbp")


def tab_app_aq_paired():
    rows = []
    for _, r in aqp.iterrows():
        text = (r.comparison.replace(" vs ", " $-$ ").replace(" (main question)", ""))
        rows.append(f"    {text} & {f(r.mean_diff, 2, sign=True)} {ci(r.lo, r.hi, 2)} & {count(r.weeks_better, r.n_full_weeks)} \\\\")
    header = "    Comparison (first minus second) & Difference [95\\% CI] & Better \\\\"
    caption = ("\\textbf{Paired comparisons on the Air Quality test period.} First minus second, in sensor units, so "
               "negative differences favor the first. \\emph{Better}: full test weeks in which the first has the lower "
               "MAE.")
    return table(caption, "tab:aqpaired", "@{}lrr@{}", header, rows, size="footnotesize", tabcolsep="6pt", placement="htbp")




BLOCKS = {
    "TAB_SIM_MEANS": tab_sim_means, "TAB_SIM_PAIRED": tab_sim_paired, "TAB_AQ_TEST": tab_aq_test,
    "TAB_APP_PAIRED_EXTRA": tab_app_paired_extra,
    "TAB_APP_GRID_SIM": tab_app_grid_sim, "TAB_APP_GRID_AQ": tab_app_grid_aq, "TAB_APP_AQ_PAIRED": tab_app_aq_paired,
}


# ------------------------------------------------------------------ write blocks
def inject(tex: str) -> str:
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(%% BEGIN GENERATED: {name}\n).*?(%% END GENERATED: {name})", re.S)
        if not pat.search(tex):
            raise SystemExit(f"marker for {name} not found in {TEX}")
        content = fn()
        tex = pat.sub(lambda m: m.group(1) + "% Generated by scripts/make_paper_tables.py from the result files; do not edit by hand.\n"
                      + content + "\n" + m.group(2), tex)
    return tex


# ------------------------------------------------------------------ checks
def number_pool():
    vals = []
    files = [F / "summary.csv", F / "paired_differences.csv", F / "recovery_summary.csv", F / "recovery_paired.csv",
             D / "summary.csv", D / "paired_differences.csv", D / "cusum_selection_summary.csv",
             D / "ss_cusum_selection_summary.csv", D / "alpha_selection_summary.csv", A / "test_summary.csv",
             A / "test_paired.csv", A / "dev_policy_grid.csv", A / "dev_alpha_selection.csv"]
    for p in files:
        df = pd.read_csv(p)
        vals += [abs(v) for v in df.select_dtypes("number").to_numpy().ravel() if np.isfinite(v)]
    for p in (D / "selected_params.json", A / "aq_selected_params.json", F / "config.json"):
        vals += [abs(float(m)) for m in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", p.read_text())]
    vals += [float(m) for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", Path("src/config.py").read_text())]
    vals += [float(m) for m in re.findall(r"\d+(?:\.\d+)?", (A / "data_audit.txt").read_text())]
    # per-seed refit statistics quoted in the text (detection table)
    for pol in ("cusum", "ss_cusum", "periodic"):
        for cond in ("abrupt", "gradual", "none"):
            s = per[(per.condition == cond) & (per.policy == pol)]
            vals += [s.n_refits.mean(), s.n_refits_pre_change.mean(), s.first_refit_after_change.median()]
    # the illustrated development series (Figure fig:cusum): refit hours relative to the change
    rt = pd.read_csv(D / "refit_times.csv")
    ex = rt[(rt.seed == 0) & (rt.condition == "abrupt") & (rt.policy == "cusum")]
    vals += [abs(t - C.CHANGE_INDEX) for t in ex.refit_time]
    pool = set(GENERATED_NUMBERS)
    for v in vals:
        for nd in range(0, 5):
            pool.add(f"{v:.{nd}f}")
    for v in cusum_arl_numbers():          # analytic approximations, quoted rounded to the nearest 1 or 10 hours
        pool.update({f"{v:.0f}", f"{round(v, -1):.0f}"})
    return pool


def cusum_arl(mu, k, h):
    """Siegmund (1985) approximation to the average run length of a one-sided CUSUM whose standardized
    increments are independent N(mu, 1): ARL = (exp(-2 d b) + 2 d b - 1) / (2 d^2), d = mu - k, b = h + 1.166."""
    d, b = mu - k, h + 1.166
    return (np.exp(-2 * d * b) + 2 * d * b - 1) / (2 * d * d)


def cusum_arl_numbers():
    """Run lengths quoted in Section 4: hours between false alarms (two-sided, no change) for both selected
    settings, and the expected delay of the ridge setting for the simulated shift of 0.6 innovation SDs."""
    p = json.loads((D / "selected_params.json").read_text())
    arl0 = [cusum_arl(0.0, p[kk], p[hh]) / 2 for kk, hh in (("k", "h"), ("ss_k", "ss_h"))]
    delay = cusum_arl((1 - C.PHI) * C.SHIFT_SIZE / p["sigma_val"], p["k"], p["h"])
    return arl0 + [delay]


DERIVED_OK = {"0.6": "(1 - 0.7) x 2, derived in the text", "1.1": "recovery margin (config)",
              "0.35": "0.6 - k, derived in the text", "99": "1299 - 1200 (first periodic refit with post-change data)"}


def check_numbers(tex: str):
    text = re.sub(r"%% BEGIN GENERATED: (\w+)\n.*?%% END GENERATED: \1", " ", tex, flags=re.S)
    text = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())        # drop comments
    a = text.find("\\begin{abstract}")                   # abstract and every main-text section
    b = text.find("\\begin{thebibliography}")
    c = text.find("\\appendix")
    body = text[a:b] + "\n" + text[c:]
    body = re.sub(r"\\(label|ref|citealp|citealt|citep|citet|cite|url|includegraphics|texttt|eqref)(\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\d{4}-\d{2}-\d{2}( \d{2}:\d{2})?", " ", body)                           # dates checked in the audit
    body = re.sub(r"(\d+)\{,\}(\d{3})", r"\1\2", body)                                      # 10{,}000
    body = re.sub(r"(?<=\d)--(?=\d)", " ", body)                                            # ranges 0--499
    pool = number_pool()
    flagged = []
    for m in re.finditer(r"(?<![A-Za-z\\_^])\d+(?:\.\d+)?", body):
        tok = m.group(0)
        if tok in pool or tok in DERIVED_OK:
            continue
        ctx = body[max(0, m.start() - 45): m.end() + 25].replace("\n", " ")
        flagged.append((tok, ctx))
    return flagged


def check_structure(tex: str):
    problems = []
    clean = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())
    clean = re.sub(r"\\[{}]", "", clean)
    depth = 0
    for i, ch in enumerate(clean):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append(f"unbalanced '}}' near: {clean[max(0, i - 60): i + 10]!r}")
            depth = 0
    if depth:
        problems.append(f"{depth} unclosed '{{'")
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            problems.append(f"environment mismatch at \\end{{{m.group(2)}}}")
    if stack:
        problems.append(f"unclosed environments: {stack}")
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    for r in set(re.findall(r"\\ref\{([^}]+)\}", clean)):
        if r not in labels:
            problems.append(f"\\ref{{{r}}} has no matching \\label")
    keys = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", clean))
    for k in set(sum((s.split(",") for s in re.findall(r"\\cite(?:p|t|alp|alt)?(?:\[[^\]]*\])*\{([^}]+)\}", clean)), [])):
        if k.strip() not in keys:
            problems.append(f"citation {k.strip()!r} has no \\bibitem")
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        if not (TEX.parent / fig).exists():
            problems.append(f"missing figure file {fig}")
    return problems


if __name__ == "__main__":
    tex = inject(TEX.read_text())
    TEX.write_text(tex)
    print(f"wrote {len(BLOCKS)} generated blocks into {TEX}")
    flagged = check_numbers(tex)
    print(f"\nnumbers in the hand-written text not found in the result files: {len(flagged)}")
    for tok, ctx in flagged:
        print(f"  {tok:>8}  ...{ctx}...")
    problems = check_structure(tex)
    print(f"\nLaTeX structure problems: {len(problems)}")
    for p in problems:
        print("  " + p)
