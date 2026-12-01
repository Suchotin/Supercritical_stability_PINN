"""Summarize only the COMPLETE six-run, 50k-step Adam extension.

Reads existing metrics and writes reports/one figure to comparison_extended.
No training, reference fitting, or checkpoint selection is performed here.
Run only after donor/mls x seeds 0, 1, 2 all reach 50,000 steps.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
METHODS = ("donor", "mls")
SEEDS = (0, 1, 2)
STEPS = (10000, 20000, 30000, 50000)
DECAY_STEPS = (60000, 70000)
COMPARISONS = ("error_to_continuous", "error_to_discrete")
FIELDS = ("G", "h_over_rise")
COLORS = {"donor": "#075fc3", "mls": "#d77314"}
LABELS = {"donor": "PINN: донорная схема", "mls": "PINN: полная Type-B"}


def read_complete_runs(directory: Path):
    """Fail before writing anything if one run is incomplete or unreproduced."""
    runs = {}
    missing = []
    for method in METHODS:
        for seed in SEEDS:
            path = directory / f"{method}_seed{seed}" / "metrics.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            run = json.loads(path.read_text())
            if run.get("method") != method or run.get("seed") != seed:
                raise ValueError(f"Run identity mismatch: {path}")
            for step in STEPS:
                if str(step) not in run.get("stages", {}):
                    missing.append(f"{path}: stage {step}")
            runs[(method, seed)] = run
    if missing:
        raise RuntimeError("Extension is not complete; no report written:\n" + "\n".join(missing))
    for (method, seed), run in runs.items():
        first = run["stages"]["10000"]
        if first.get("reproduction_max_parameter_difference") != 0.0:
            raise ValueError(f"10k weights not exactly reproduced: {method}, seed {seed}")
        if abs(first.get("reproduction_loss_difference", np.inf)) >= 1e-18:
            raise ValueError(f"10k loss not reproduced: {method}, seed {seed}")
        previous_best = np.inf
        for step in STEPS:
            stage = run["stages"][str(step)]
            if stage.get("total_steps") != step or not 0 <= stage["selected_step"] <= step:
                raise ValueError(f"Invalid checkpoint metadata: {method}, seed {seed}, {step}")
            if not np.isfinite(stage["loss"]) or stage["loss"] > previous_best * (1 + 1e-12):
                raise ValueError(f"Best training loss increased: {method}, seed {seed}, {step}")
            previous_best = stage["loss"]
            for comparison in COMPARISONS:
                for field in FIELDS:
                    for metric in ("rms", "max"):
                        value = stage[comparison][field][metric]
                        if not np.isfinite(value) or value < 0:
                            raise ValueError(f"Invalid error: {method}, seed {seed}, {step}")
    return runs


def statistics(values):
    values = [float(value) for value in values]
    return dict(min_percent=min(values), median_percent=float(np.median(values)),
                max_percent=max(values), all_percent=values, seeds=list(SEEDS))


def add_completed_decay(runs, directory):
    """Include decay only if all six runs reach 70k; never mix unequal budgets."""
    pending = []
    decay_runs = {}
    for method in METHODS:
        for seed in SEEDS:
            path = directory / f"{method}_seed{seed}" / "metrics.json"
            if not path.is_file():
                pending.append(str(path))
                continue
            run = json.loads(path.read_text())
            if run.get("method") != method or run.get("seed") != seed:
                raise ValueError(f"Decay identity mismatch: {path}")
            if any(str(step) not in run.get("stages", {}) for step in (50000, *DECAY_STEPS)):
                pending.append(f"{path}: stages 50000/60000/70000")
            decay_runs[(method, seed)] = run
    status = dict(directory=str(directory), included=not pending, incomplete=pending)
    if pending:
        return runs, STEPS, status
    merged = copy.deepcopy(runs)
    for key, run in decay_runs.items():
        if run["stages"]["50000"] != runs[key]["stages"]["50000"]:
            raise ValueError(f"Decay does not start from this exact 50k result: {key}")
        previous_best = run["stages"]["50000"]["loss"]
        for step in DECAY_STEPS:
            stage = run["stages"][str(step)]
            if stage.get("total_steps") != step or not 0 <= stage["selected_step"] <= step:
                raise ValueError(f"Invalid decay checkpoint metadata: {key}, {step}")
            if not np.isfinite(stage["loss"]) or stage["loss"] > previous_best * (1 + 1e-12):
                raise ValueError(f"Best decay loss increased: {key}, {step}")
            previous_best = stage["loss"]
            for comparison in COMPARISONS:
                for field in FIELDS:
                    for metric in ("rms", "max"):
                        if not np.isfinite(stage[comparison][field][metric]) or stage[comparison][field][metric] < 0:
                            raise ValueError(f"Invalid decay error: {key}, {step}")
            merged[key]["stages"][str(step)] = stage
    return merged, (*STEPS, *DECAY_STEPS), status


def aggregate(runs, fvm, original_protocol, steps, decay_status):
    summary = {
        "description": "Fixed-settings Adam extension; best training-loss checkpoint available at each step budget",
        "steps": list(steps), "seeds": list(SEEDS),
        "original_protocol": original_protocol,
        "extension_protocol": {
            "optimizer": "Adam", "learning_rate": 0.001, "learning_rate_schedule": None,
            "initial_10k": "replayed from the same seeds; saved best weights match exactly",
            "optimizer_state": "continuous Adam moments throughout all 50k updates",
            "checkpoint_selection": "minimum training loss among evaluations every 50 steps",
            "reference_used_for_selection": False,
            "no_lbfgs_in_extension": True,
            "errors_are_percent": True,
            "evaluation_nodes": "same 128 control-volume centers for all methods",
            "G_normalization": "continuous steady reference mass flow",
            "h_normalization": "continuous steady outlet-minus-inlet enthalpy rise",
        },
        "reproduction_10k": [], "stages": {}, "baselines": {},
        "decay_status": decay_status,
    }
    if decay_status["included"]:
        summary["separate_optimization_change"] = dict(
            start_step=50000, retains_adam_moments=True, uses_current_not_best_model=True,
            learning_rate_intervals=[dict(start=50000, end=60000, lr=1e-4), dict(start=60000, end=70000, lr=1e-5)],
            pure_extension_at_fixed_lr=False,
            limitation="No matched 70k constant-lr control: 50k-to-70k also increases the step budget.")
    for method in METHODS:
        for seed in SEEDS:
            stage = runs[(method, seed)]["stages"]["10000"]
            summary["reproduction_10k"].append(dict(
                method=method, seed=seed,
                max_parameter_difference=stage["reproduction_max_parameter_difference"],
                loss_difference=stage["reproduction_loss_difference"]))
    for method, data in (("donor", fvm), ("mls", fvm["central_discrete"])):
        summary["baselines"][method] = {}
        for field, key in (("G", "G_star"), ("h_over_rise", "h_star_normalized_by_rise")):
            data_field = data["errors_at_cv_centers"][key]
            summary["baselines"][method][field] = {
                "rms_percent": 100 * data_field["rms_relative_to_scale"],
                "max_percent": 100 * data_field["max_relative_to_scale"],
            }
    rows = []
    for step in steps:
        summary["stages"][str(step)] = {}
        for method in METHODS:
            group = [runs[(method, seed)]["stages"][str(step)] for seed in SEEDS]
            entry = {}
            for comparison in COMPARISONS:
                entry[comparison] = {}
                for field in FIELDS:
                    entry[comparison][field] = {
                        metric: statistics([100 * stage[comparison][field][metric] for stage in group])
                        for metric in ("rms", "max")
                    }
            entry["loss_by_seed"] = [stage["loss"] for stage in group]
            entry["selected_step_by_seed"] = [stage["selected_step"] for stage in group]
            entry["elapsed_seconds_by_seed"] = [stage.get("seconds", runs[(method, seed)]["stages"]["50000"]["seconds"] + stage.get("additional_seconds", 0)) for seed, stage in zip(SEEDS, group)]
            entry["max_admissibility_penalty"] = max(stage["admissibility_penalty"] for stage in group)
            entry["max_abs_global_energy_defect_percent"] = max(abs(stage["energy_global_relative"]) * 100 for stage in group)
            entry["max_abs_global_mass_defect_percent"] = max(abs(stage["mass_global_relative"]) * 100 for stage in group)
            summary["stages"][str(step)][method] = entry
            for seed, stage in zip(SEEDS, group):
                row = dict(method=method, seed=seed, total_steps=step,
                           phase="fixed_lr" if step <= 50000 else "reduced_lr",
                           lr_previous_interval=1e-3 if step <= 50000 else (1e-4 if step == 60000 else 1e-5),
                           selected_step=stage["selected_step"], loss=stage["loss"],
                           seconds=entry["elapsed_seconds_by_seed"][SEEDS.index(seed)])
                for comparison in COMPARISONS:
                    suffix = "continuous" if comparison == "error_to_continuous" else "discrete"
                    for field in FIELDS:
                        for metric in ("rms", "max"):
                            row[f"{field}_{metric}_to_{suffix}_percent"] = 100 * stage[comparison][field][metric]
                row["mass_global_signed_percent"] = 100 * stage["mass_global_relative"]
                row["energy_global_signed_percent"] = 100 * stage["energy_global_relative"]
                row["admissibility_penalty"] = stage["admissibility_penalty"]
                rows.append(row)
    summary["median_rmse_ratio_50k_over_10k"] = {}
    for method in METHODS:
        summary["median_rmse_ratio_50k_over_10k"][method] = {}
        for comparison in COMPARISONS:
            ratios = {}
            for field in FIELDS:
                first = summary["stages"]["10000"][method][comparison][field]["rms"]["median_percent"]
                last = summary["stages"]["50000"][method][comparison][field]["rms"]["median_percent"]
                ratios[field] = last / first if first else None
            summary["median_rmse_ratio_50k_over_10k"][method][comparison] = ratios
    if decay_status["included"]:
        summary["median_rmse_ratio_70k_decay_over_50k"] = {}
        for method in METHODS:
            summary["median_rmse_ratio_70k_decay_over_50k"][method] = {}
            for comparison in COMPARISONS:
                ratios = {}
                for field in FIELDS:
                    first = summary["stages"]["50000"][method][comparison][field]["rms"]["median_percent"]
                    last = summary["stages"]["70000"][method][comparison][field]["rms"]["median_percent"]
                    ratios[field] = last / first if first else None
                summary["median_rmse_ratio_70k_decay_over_50k"][method][comparison] = ratios
    return summary, rows


def make_figure(runs, summary, directory):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.5), sharex=True)
    fig.subplots_adjust(left=.09, right=.985, top=.82, bottom=.18, hspace=.30, wspace=.24)
    steps = summary["steps"]
    decay = summary["decay_status"]["included"]
    x = np.asarray(steps) / 1000
    for row, comparison in enumerate(COMPARISONS):
        for col, field in enumerate(FIELDS):
            ax = axes[row, col]
            for method in METHODS:
                values = np.asarray([[100 * runs[(method, seed)]["stages"][str(step)][comparison][field]["rms"]
                                      for step in steps] for seed in SEEDS])
                if np.any(values <= 0):
                    raise ValueError("Log-scale plot requires positive errors")
                for seed, values_seed, style in zip(SEEDS, values, ("-", "--", ":")):
                    ax.plot(x, values_seed, color=COLORS[method], linestyle=style,
                            marker="o", markersize=3, linewidth=.9, alpha=.48)
                ax.fill_between(x, values.min(0), values.max(0), color=COLORS[method], alpha=.09)
                ax.plot(x, np.median(values, axis=0), color=COLORS[method], marker="o",
                        markersize=5, linewidth=2.4, zorder=5)
                if row == 0:
                    base = summary["baselines"][method][field]["rms_percent"]
                    ax.axhline(base, color=COLORS[method], linestyle=(0, (5, 3)), alpha=.75, linewidth=1.3)
            ax.set_yscale("log")
            ax.set_xticks(x, [str(int(value)) for value in x])
            ax.set_xlim(9, x[-1] + 1)
            if decay:
                ax.axvspan(50, 70, color="#596579", alpha=.055, zorder=0)
                ax.axvline(50, color="#667085", linestyle=":", linewidth=1)
                ax.axvline(60, color="#667085", linestyle=":", linewidth=1)
            ax.grid(axis="y", which="both", alpha=.15)
            ax.grid(axis="x", alpha=.10)
            title = "Массовый расход G" if field == "G" else "Энтальпия h"
            target = "к непрерывному эталону" if row == 0 else "к решению своей дискретной схемы"
            ax.set_title(f"{title}: ошибка {target}", fontsize=11, pad=11)
            ax.set_ylabel("Среднеквадратичная ошибка, %")
            if row == 1:
                ax.set_xlabel("Число шагов Adam, тыс.")
    handles = [Line2D([0], [0], color=COLORS[m], lw=2.4, marker="o", label=LABELS[m]) for m in METHODS]
    handles.append(Line2D([0], [0], color="#707070", lw=1.3, linestyle=(0, (5, 3)),
                          label="Численный контроль той же схемы (верхний ряд)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .905),
               ncol=3, frameon=False, fontsize=10)
    title = "Дольше обучать и уменьшать шаг: 10 000 → 70 000 шагов" if decay else "Помогает ли более долгое обучение: 10 000 → 50 000 шагов"
    fig.suptitle(title, y=.975,
                 fontsize=16, fontweight="bold")
    subtitle = ("Adam: до 50 тыс. — lr=0,001; 50–60 тыс. — 0,0001; 60–70 тыс. — 0,00001 (серая область)"
                if decay else "Adam: неизменный шаг обучения 0,001; одна сеть 4×60; три парные инициализации")
    fig.text(.5, .925, subtitle,
             ha="center", fontsize=11)
    fig.text(.5, .035,
             "Толстые линии — медианы; тонкие линии — три запуска; полоса — диапазон min–max.\n"
             "В каждой точке показано лучшее по обучающему loss состояние за доступное число шагов.\n"
             "Энтальпия нормирована на полный прирост при нагреве. Ошибка решения не участвовала в выборе состояния.",
             ha="center", fontsize=10, linespacing=1.4)
    fig.savefig(directory / "convergence.png", dpi=190)
    plt.close(fig)


def protocol_text(summary):
    decay = summary["decay_status"]["included"]
    lines = [
        "ПРОДЛЕНИЕ СТАЦИОНАРНОГО СРАВНЕНИЯ: ADAM 10 000 → 50 000 ШАГОВ", "",
        "Проверены шесть завершённых запусков: donor и mls, seed=0,1,2.",
        "Обе сети: 4 скрытых слоя по 60, SiLU, float64; одна сетка 128 центров КО.",
        "До 50000 шагов Adam lr=0.001 без изменения скорости обучения, без L-BFGS.",
        "Начальные 10000 шагов воспроизведены с теми же seed: сохранённые лучшие веса совпали точно.",
        "Далее обучение непрерывно продолжалось с текущим состоянием сети и моментами Adam.",
        "В точках 10000, 20000, 30000, 50000 оценивается лучшее по loss состояние из всех доступных контрольных точек.",
        "Loss проверяется каждые 50 шагов. Это не обязательно состояние после последнего шага.",
        "Временная загрузка лучшего состояния для оценки не изменяет дальнейшую траекторию оптимизации.",
        "Эталон не используется для обучения, выбора начальных весов или checkpoint.", "",
        "ОПРЕДЕЛЕНИЯ ОШИБОК",
        "RMSE_G = sqrt(mean((G_i-G_ref,i)^2))/G_ref; результат умножен на 100 %.",
        "RMSE_h = sqrt(mean((h_i-h_ref,i)^2))/(h_cont(L)-h_in); результат умножен на 100 %.",
        "Обе ошибки считаются в одних 128 центрах КО.",
        "К непрерывному эталону: полная ошибка сети и пространственной схемы.",
        "К решению своей дискретной схемы: ошибка нейросетевого решения фиксированных дискретных уравнений.",
        "Для donor дискретный контроль — исходное численное МКО; для mls — численный контроль полной Type-B реконструкции.",
        "Нормировки одинаковы для обеих разновидностей ошибки и взяты из непрерывного эталона.", "",
        "УСЛОВИЯ СРАВНЕНИЯ",
        "Используются исходный донорный оператор и полная квадратичная Type-B реконструкция G_f,h_f с Phi_f=G_f*h_f.",
        "Для Type-B: re=3.1 Δz, rs=0.2 Δz. В этом опыте регулярная сетка и общие грани.",
        "Это стационарная адаптация LSFVP, не точная копия авторского кода и не опыт с несовпадающими виртуальными объёмами.",
        "Входная энтальпия задаётся в граничном потоке; h_network(0) не закреплена.",
        "Общая midpoint-квадратура импульса, выходная плотность из выходного состояния каждой схемы.",
        "Сравниваются пространственные схемы, включая выходную грань, при одинаковых сети и оптимизации.", "",
        "РЕЗУЛЬТАТЫ: МЕДИАНА [MIN, MAX] ПО ТРЁМ SEED, ПРОЦЕНТЫ",
    ]
    if decay:
        lines.extend(["", "ОТДЕЛЬНОЕ ИЗМЕНЕНИЕ ОПТИМИЗАЦИИ ПОСЛЕ 50000 ШАГОВ",
                      "Все шесть запусков продолжены из текущего состояния 50000 с сохранением моментов Adam.",
                      "Дополнительные 10000 шагов при lr=0.0001, затем 10000 при lr=0.00001.",
                      "Данные 50000 совпадают с результатами основного продления; контрольные бюджеты 60000 и 70000 показаны отдельно.",
                      "Это уже не продление с неизменными настройками: меняются и число шагов, и lr.",
                      "Контроля с неизменным lr до 70000 здесь нет; причинный эффект только снижения lr не изолирован.", ""])
    else:
        lines.extend(["", "Снижение lr не включено: нет полного набора шести завершённых запусков до70000.", ""])
    for step in summary["steps"]:
        lines.extend(["", f"После {step} шагов:"])
        for method in METHODS:
            data = summary["stages"][str(step)][method]
            lines.append(f"  {method}; выбранные шаги seed0/1/2: {data['selected_step_by_seed']}")
            for comparison in COMPARISONS:
                title = "к непрерывному эталону" if comparison == "error_to_continuous" else "к своей дискретной схеме"
                for field in FIELDS:
                    stat = data[comparison][field]["rms"]
                    lines.append(f"    RMSE {field}, {title}: {stat['median_percent']:.9g} "
                                 f"[{stat['min_percent']:.9g}, {stat['max_percent']:.9g}] %")
    lines.extend(["", "ОТНОШЕНИЕ МЕДИАН RMSE: 50000 / 10000 (МЕНЬШЕ 1 — УМЕНЬШЕНИЕ ОШИБКИ)"])
    for method in METHODS:
        for comparison in COMPARISONS:
            for field in FIELDS:
                ratio = summary["median_rmse_ratio_50k_over_10k"][method][comparison][field]
                lines.append(f"  {method}, {comparison}, {field}: {ratio:.9g}" if ratio is not None else f"  {method}, {comparison}, {field}: не определено")
    if decay:
        lines.extend(["", "ОТНОШЕНИЕ МЕДИАН RMSE ПОСЛЕ СНИЖЕНИЯ LR: 70000 / 50000"])
        for method in METHODS:
            for comparison in COMPARISONS:
                for field in FIELDS:
                    ratio = summary["median_rmse_ratio_70k_decay_over_50k"][method][comparison][field]
                    lines.append(f"  {method}, {comparison}, {field}: {ratio:.9g}" if ratio is not None else f"  {method}, {comparison}, {field}: не определено")
    lines.extend(["", "ГРАНИЦЫ ВЫВОДА",
                  "Изменялись начальные веса сети (seed); веса слагаемых функции потерь здесь не варьировались.",
                  "Продление уменьшает лучший обучающий loss, но ошибка решения не обязана убывать монотонно.",
                  "Дорешивание сети не устраняет пространственную погрешность выбранной схемы.",
                  "Три seed описывают этот опыт; это не оценка распределения результатов всех возможных инициализаций.",
                  "Один стационарный режим не устанавливает точность нестационарных расчётов, DR или порога колебаний.",
                  "Сохранённые времена — диагностические; параллельный запуск не является контролируемым тестом быстродействия.", "",
                  "ФАЙЛЫ",
                  "summary.json — min/max/median и все индивидуальные значения в процентах.",
                  f"errors.csv — все {6 * len(summary['steps'])} измерений: 2 метода × 3 seed × {len(summary['steps'])} бюджетов шагов.",
                  "convergence.png — полная ошибка и ошибка относительно своей дискретной схемы.",
                  "*_seed*/metrics.json — исходные результаты; last_checkpoint.pt — текущая сеть и состояние Adam."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=HERE / "comparison_extended")
    parser.add_argument("--decay-directory", type=Path, default=HERE / "comparison_decay")
    args = parser.parse_args()
    runs = read_complete_runs(args.directory)
    runs, steps, decay_status = add_completed_decay(runs, args.decay_directory)
    fvm = json.loads((HERE / "fvm_reference.json").read_text())
    original_protocol = json.loads((HERE / "comparison" / "protocol.json").read_text())
    summary, rows = aggregate(runs, fvm, original_protocol, steps, decay_status)
    make_figure(runs, summary, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with (args.directory / "errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.directory / "protocol.txt").write_text(protocol_text(summary))
    print(json.dumps({"directory": str(args.directory), "runs": len(runs), "measurements": len(rows),
                      "decay_included": decay_status["included"],
                      "median_rmse_ratio_50k_over_10k": summary["median_rmse_ratio_50k_over_10k"],
                      "median_rmse_ratio_70k_decay_over_50k": summary.get("median_rmse_ratio_70k_decay_over_50k")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
