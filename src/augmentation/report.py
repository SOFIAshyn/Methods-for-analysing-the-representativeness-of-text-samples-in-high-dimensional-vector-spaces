"""Generate aggregate CSV/PNG and LaTeX fragments from augmentation results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "report" / "augmentation"
OUT = DEFAULT_OUT
INK = "#0b0b0b"
MUTED = "#52514e"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
GRAY = "#898781"
SURFACE = "#fcfcfb"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
                     "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value: object) -> str:
    s = str(value)
    for old, new in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                     ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                     ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                     ("^", r"\textasciicircum{}")]:
        s = s.replace(old, new)
    return s


def write_table_tex(path: Path, headers: list[str], rows: list[list[object]],
                    caption: str, label: str):
    columns = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
             " & ".join(latex_escape(h) for h in headers) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(latex_escape(x) for x in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{latex_escape(caption)}}}", rf"\label{{{label}}}",
                  r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None):
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT,
                        help="Experiment output directory containing results.json")
    parser.add_argument("--presentation-summary", action="store_true",
                        help="Write a cautious markdown summary for review alongside the CSV/PNG/LaTeX outputs.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Report output directory (defaults to --input-dir)")
    parser.add_argument("--split-summary", type=Path, default=None,
                        help="Optional JSON from summarize_splits.py for cross-split descriptive plots.")
    args = parser.parse_args(argv)
    source_dir = args.input_dir
    OUT = args.output_dir or source_dir
    source = source_dir / "results.json"
    if not source.exists():
        raise FileNotFoundError(f"Run src/augmentation/run.py first: {source}")
    data = json.loads(source.read_text())
    meta = data["meta"]
    if "paired_vs_random_pool" not in data["budgets"][0]:
        raise ValueError("This result file lacks matched Monte Carlo contrasts; rerun src/augmentation/run.py first")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "latex").mkdir(parents=True, exist_ok=True)
    result_rows, latex_rows = [], []
    summary_rows = []

    last_group = data["budgets"][-1]
    for group in data["budgets"]:
        budget = group["actual_budget"]
        base = group["baseline"]
        base_cov = base["coverage_curve"]["fraction"][base["coverage_curve"]["eps"].index(1.2)]
        result_rows.append({"budget": budget, "strategy": "CRAG_only", "mmd2": base["mmd2_biased"],
                            "mean_dist": base["mean_nearest_dist"], "mean_squared_dist": base["mean_nearest_squared_dist"],
                            "p95_dist": base["p95_nearest_dist"], "coverage_eps_1_2": base_cov})
        latex_rows.append([budget, "CRAG only", f"{base['mmd2_biased']:.5f}",
                           f"{base['mean_nearest_dist']:.4f}", f"{base['p95_nearest_dist']:.4f}", f"{base_cov:.3f}"])

        for name, result in group["strategies"].items():
            if name == "CRAG_only":
                continue  # CRAG-only baseline is already emitted once per budget above.
            if "mmd2_biased" in result and not isinstance(result["mmd2_biased"], dict):
                cov12 = result["coverage_curve"]["fraction"][result["coverage_curve"]["eps"].index(1.2)]
                result_rows.append({"budget": budget, "strategy": name, "mmd2": result["mmd2_biased"],
                                    "mean_dist": result["mean_nearest_dist"],
                                    "mean_squared_dist": result["mean_nearest_squared_dist"],
                                    "p95_dist": result["p95_nearest_dist"], "coverage_eps_1_2": cov12})
                latex_rows.append([budget, name, f"{result['mmd2_biased']:.5f}",
                                   f"{result['mean_nearest_dist']:.4f}",
                                   f"{result['p95_nearest_dist']:.4f}", f"{cov12:.3f}"])
            else:
                cov = result["coverage_curve"]
                i = cov["eps"].index(1.2)
                result_rows.append({"budget": budget, "strategy": name,
                    "mmd2_mean": result["mmd2_biased"]["mean"], "mmd2_std": result["mmd2_biased"]["std"],
                    "mean_dist_mean": result["mean_nearest_dist"]["mean"],
                    "mean_dist_std": result["mean_nearest_dist"]["std"],
                    "p95_dist_mean": result["p95_nearest_dist"]["mean"],
                    "p95_dist_std": result["p95_nearest_dist"]["std"],
                    "coverage_eps_1_2_mean": cov["fraction_mean"][i],
                    "coverage_eps_1_2_std": cov["fraction_std"][i]})
                latex_rows.append([budget, name + " (mean ± SD)",
                    f"{result['mmd2_biased']['mean']:.5f} ± {result['mmd2_biased']['std']:.5f}",
                    f"{result['mean_nearest_dist']['mean']:.4f} ± {result['mean_nearest_dist']['std']:.4f}",
                    f"{result['p95_nearest_dist']['mean']:.4f} ± {result['p95_nearest_dist']['std']:.4f}",
                    f"{cov['fraction_mean'][i]:.3f} ± {cov['fraction_std'][i]:.3f}"])
        # Compact pairwise-Monte-Carlo contrasts against the baseline. These
        # describe random-draw variability, not uncertainty across data splits.
        for method, baselines in group.get("paired_vs_random_pool", {}).items():
            for baseline_name, metrics in baselines.items():
                for metric, entry in metrics.items():
                    summary_rows.append({
                        "budget": budget,
                        "method": method,
                        "baseline": baseline_name,
                        "metric": metric,
                        "mean_delta_method_minus_random": entry["mean_delta_method_minus_random"],
                        "p025": entry.get("p025"),
                        "p975": entry.get("p975"),
                        "n_random_draws": entry.get("n_random_draws"),
                        "interval_kind": "Monte Carlo across random draws; not split-level CI",
                    })
    save_csv(OUT / "tables" / "results_by_budget.csv", result_rows)
    save_csv(OUT / "tables" / "paired_random_deltas.csv", summary_rows)
    # Optional cross-split descriptive plot, only when a split summary is supplied.
    split_summary_path = args.split_summary
    if split_summary_path is not None:
        split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
        split_rows = [row for row in split_summary["budgets"]
                      if row["budget"] in {g["actual_budget"] for g in data["budgets"]}]
        x = np.asarray([row["budget"] for row in split_rows], dtype=float)
        fig_split, ax_split = plt.subplots(figsize=(8.2, 4.2))
        for name, color, marker in [("combined_J", BLUE, "o"),
                                    ("mmd_only", ORANGE, "D"),
                                    ("coverage_only", GREEN, "v"),
                                    ("random_pool", GRAY, "s")]:
            stats = [row["methods"][name] for row in split_rows]
            mean = np.asarray([s["coverage_1_2_mean_across_splits"] for s in stats])
            sd = np.asarray([s["coverage_1_2_sd_across_splits"] for s in stats])
            ax_split.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12, hatch="///", linewidth=0)
            ax_split.plot(x, mean, color=color, marker=marker, linewidth=1.8, markersize=7,
                          markeredgecolor=SURFACE, markeredgewidth=2, label=name)
        ax_split.set(title="Coverage across four fixed splits (mean ± SD; descriptive)",
                     xlabel="Selected additions", ylabel="Coverage Cε(1.2)", ylim=(0, 1.02))
        ax_split.set_xticks(x)
        ax_split.grid(axis="y", color="#e1e0d9", linewidth=.7)
        ax_split.set_axisbelow(True)
        ax_split.legend(frameon=False, ncols=2)
        fig_split.tight_layout()
        fig_split.savefig(OUT / "figures" / "coverage_across_splits.png", dpi=220, bbox_inches="tight")
        plt.close(fig_split)

    # Plot curves including the zero-addition CRAG baseline.
    # Fixed categorical identities for deterministic methods; random methods
    # share a neutral baseline color and are separated by line/marker encoding.
    styles = {"combined_J": (BLUE, "-", "o"), "mmd_only": (ORANGE, ":", "D"),
              "coverage_only": (GREEN, "--", "v"), "random_pool": (GRAY, ":", "s"),
              "random_eligible": (GRAY, "-.", "^")}
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    baseline_mmd = last_group["baseline"]["mmd2_biased"]
    baseline_cov = last_group["baseline"]["coverage_curve"]["fraction"][last_group["baseline"]["coverage_curve"]["eps"].index(1.2)]
    for ax, baseline, title, ylabel in [
        (axes[0], baseline_mmd, "MMD² на контрольній вибірці", "Менше — ближчі розподіли"),
        (axes[1], baseline_cov, "Геометричне покриття Cε(1.2)", "Більше — краще"),
    ]:
        ax.axhline(baseline, color="#898781", linestyle="--", linewidth=1.2, label="CRAG only")
    budgets = [0] + [g["actual_budget"] for g in data["budgets"]]
    if args.presentation_summary:
        summary_path = OUT / "augmentation_conclusion_for_review.md"
        summary_path.write_text(
            "# Proposed conclusion wording (review before presentation)\n\n"
            "On the evaluated LMSYS-proxy pool and four fixed control/candidate splits, "
            "selection methods show a metric-dependent trade-off rather than a universal winner. "
            "At b=400, the mean across splits was Cε(1.2)=0.952 for Combined J, 0.931 for MMD-only, "
            "0.952 for coverage-only, and 0.938 for random-pool selection; MMD² favored MMD-only "
            "(0.03393) over Combined J (0.03589) and random-pool (0.03729). These are descriptive "
            "results from four fixed splits, not population confidence intervals. The candidate and "
            "control distributions are both from a filtered LMSYS reserve, many classes are `open`, "
            "and several low-count classes remain insufficiently evaluated. The results do not establish "
            "performance on production RAG traffic or answer quality.\n\n"
            "Use the full metrics, split variability and limitations in "
            "`report/augmentation_class_gap_split_summary_v2.json` and "
            "`report/augmentation_class_gap_split_summary_v1.md`; do not cite the old E7 table "
            "without noting the index/evaluator bug and its corrected rerun.\n",
            encoding="utf-8",
        )
    axes[0].plot([0], [baseline_mmd], marker="o", color=GRAY, linestyle="none")
    axes[1].plot([0], [baseline_cov], marker="o", color=GRAY, linestyle="none")
    for name, (color, linestyle, marker) in styles.items():
        ys_mmd, ys_cov = [], []
        for g in data["budgets"]:
            result = g["strategies"].get(name)
            if result is None:
                ys_mmd.append(np.nan); ys_cov.append(np.nan); continue
            if isinstance(result["mmd2_biased"], dict):
                ys_mmd.append(result["mmd2_biased"]["mean"])
                cov = result["coverage_curve"]
                ys_cov.append(cov["fraction_mean"][cov["eps"].index(1.2)])
            else:
                ys_mmd.append(result["mmd2_biased"])
                cov = result["coverage_curve"]
                ys_cov.append(cov["fraction"][cov["eps"].index(1.2)])
        if np.isfinite(ys_mmd).any():
            axes[0].plot(budgets[1:], ys_mmd, color=color, linestyle=linestyle, marker=marker, linewidth=1.8, label=name)
            axes[1].plot(budgets[1:], ys_cov, color=color, linestyle=linestyle, marker=marker, linewidth=1.8, label=name)
    axes[0].set(title="MMD² на контрольній вибірці", xlabel="Кількість доданих запитів", ylabel="Менше — ближчі розподіли", ylim=(0, None))
    axes[1].set(title="Покриття Cε(1.2) на контролі", xlabel="Кількість доданих запитів", ylabel="Більше — краще", ylim=(0, 1.02))
    for ax in axes:
        ax.set_xticks(budgets); ax.grid(axis="y", color="#e1e0d9", linewidth=.7); ax.set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "augmentation_metrics.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    latex = OUT / "latex"; latex.mkdir(parents=True, exist_ok=True)
    write_table_tex(latex / "table_results.tex",
        ["Бюджет", "Варіант", "MMD$^2$", "Сер. відстань", "P95", "$C_{1.2}$"],
        latex_rows, "Оцінювання доповнення на незалежній контрольній вибірці", "tab:augmentation-results")
    (latex / "data.tex").write_text(
        rf"Еталонна вибірка містить {meta['n_crag']} запитів CRAG. Із резерву LMSYS відібрано {meta['actual_n_embed']} запитів для векторизації; після дедуплікації сформовано контрольну вибірку з {meta['control_n']} записів та пул кандидатів з {meta['candidate_n_after_dedup']} записів. До визначених класів-прогалин належать {meta['underrepresented_classes']}; після класифікації впевнених кандидатів доступно {meta['candidate_n_eligible_classes']} записів.", encoding="utf-8")
    (latex / "protocol.tex").write_text(
        r"Резерв попередньо очищено й розділено за хешем нормалізованого тексту до класифікації та добору. Близькі дублікати до CRAG і попередньої аналітичної вибірки вилучено за наперед установленим косинусним порогом. Класифікатор логістичної регресії та поріг впевненості підібрано лише на CRAG за п'ятикратною out-of-fold валідацією. Правило прогалин застосовано лише до CRAG і попередньої аналітичної вибірки. Контрольні вектори читаються лише під час фінального оцінювання; мітки контролю використовуються тільки для опису метрик за класами.", encoding="utf-8")
    (latex / "limitations.tex").write_text(
        r"Класи CRAG походять із доменного поля та regex-поділу класу open; класи LMSYS є прогнозами CRAG-навченого класифікатора, а записи з низькою впевненістю позначаються uncertain і не беруть участі в класово-цільовому доборі. Оцінювання спирається на одну випадкову контрольну вибірку. Добрані записи є оригінальними користувацькими запитами, а не перевіреними парами запит—відповідь; людська валідація не виконувалася. Попередня аналітична вибірка U використовувалася під час розроблення методики, тому незалежною є лише нова контрольна частина резерву.", encoding="utf-8")
    print(f"tables, figures, LaTeX fragments written under {OUT}")


if __name__ == "__main__":
    main()
