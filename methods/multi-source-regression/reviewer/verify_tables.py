"""Reconcile the manuscript TeX with archived estimates without running any training.

Run from any directory. Supply --csv PATH to save the full-precision ledger,
--tex PATH to inspect a revised source and --strict to fail on any difference.
Use --strict for release checks. The default also prints the discrepancy ledger.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "stage5_eval"
U = E / "unblinded_out"
X = ROOT / "stage5_top_tier" / "outputs"
TEX = ROOT / "manuscript" / "main.tex"
SAP = "sap_unblinded_analysis.json"
PKG = "sap_eval_crosscheck/sap_report.json"
B = "ext_b_sirbench_results.json"
A = "ext_a_neural_audit_results.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numbers(cell):
    text = cell.replace(r"\infty", "inf").replace("{,}", ",")
    return re.findall(r"NA|inf|[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)


def triple(interval):
    return [interval[k] for k in ("mean_difference", "lower", "upper")]


def printed_table_numbers(src):
    """Index TeX rows by their enclosing table's displayed number.

    The main text uses sequential captions. Each supplementary float overrides
    the number locally. Multiple labels in a single float (PNPLA3) share an ID.
    """
    table_ids = {}
    main = supplement = 0
    in_appendix = False
    start = None
    for i, raw in enumerate(src):
        line = re.split(r"(?<!\\)%", raw, maxsplit=1)[0].strip()
        if line.startswith(r"\appendix"):
            in_appendix = True
        if re.match(r"\\begin\{table\*?\}", line):
            if start is not None:
                raise ValueError(f"Nested table on line {i + 1}")
            start = i
        elif re.match(r"\\end\{table\*?\}", line):
            if start is None:
                raise ValueError(f"Unexpected table end on line {i + 1}")
            body = "\n".join(src[start:i])
            if len(re.findall(r"(?m)^\s*\\caption\{", body)) != 1:
                raise ValueError(f"Expected one table caption from line {start + 1}")
            overrides = re.findall(r"(?m)^\s*\\renewcommand\{\\thetable\}\{([^}]+)\}", body)
            if in_appendix:
                supplement += 1
                number = f"S{supplement}"
            else:
                main += 1
                number = str(main)
            if overrides != ([number] if in_appendix else []):
                raise ValueError(f"Expected Table {number} from line {start + 1}, found {overrides}")
            table_ids.update(dict.fromkeys(range(start, i + 1), number))
            start = None
    if start is not None:
        raise ValueError(f"Unclosed table from line {start + 1}")
    return table_ids


def reconcile(tex=TEX):
    """Parse data rows by LaTeX table label. Check the numeric fields in order."""
    src = Path(tex).read_text(encoding="utf-8").splitlines()
    table_ids = printed_table_numbers(src)
    rows = []
    report = read(U / PKG)["report"]
    tr1 = read(U / SAP)["tracks"]["s5_leave_family"]
    models = {k[:2]: v for k, v in tr1["models"].items()}
    primary = report["confirmatory"]["analyses"]
    secondary = report["secondary"]
    t2 = secondary[1]["analyses"]
    q = t.ppf(0.9875, 8)

    def table(label):
        (pos,) = [
            i for i, line in enumerate(src) if r"\label{tab:" + label + "}" in line
        ]
        end = next(i for i in range(pos, len(src)) if r"\end{tabular" in src[i])
        return [i for i in range(pos, end) if "&" in src[i]][1:]

    def add(idx, model, field, value, token, source, scope="core"):
        token = token.replace(",", "")
        if token in {"NA", "inf"}:
            ref = str(value)
            passed = token == ref
        else:
            printed = Decimal(token)
            ref = Decimal(str(value)).quantize(
                Decimal(1).scaleb(printed.as_tuple().exponent), rounding=ROUND_HALF_UP
            )
            passed = printed == ref
        rows.append(
            dict(
                scope=scope,
                table=table_ids[idx],
                tex_line=idx + 1,
                row=model,
                field=field,
                printed=token,
                source_value=value,
                rounded=str(ref),
                result="match" if passed else "check",
                source=source,
            )
        )

    def row(idx, model, fields, values, source, start=1, stop=None, scope="core"):
        tokens = numbers(" ".join(src[idx].split("&")[start:stop]))
        assert len(tokens) == len(values) == len(fields.split()), (table_ids[idx], idx + 1, tokens)
        for field, val, token in zip(fields.split(), values, tokens):
            add(idx, model, field, val, token, source, scope)

    cap = "model_capacity_and_architecture_table.csv"
    for idx, m in zip(
        table("capacity"), pd.read_csv(E / cap).itertuples(), strict=True
    ):
        assert m.sap_id in src[idx]
        row(
            idx,
            m.sap_id,
            "nominal active masked",
            [m.nominal_params, m.active_params, m.masked_zero_grad_params],
            cap,
            2,
            5,
        )

    mc = "pnpla3_resistance_and_cycle_mc.csv"
    sim = pd.read_csv(E / mc, keep_default_na=False)
    designs = sim[sim.bridge_total_obs.isin([0, 18])].groupby("design", sort=False)
    for idx, (design, sub) in zip(table("pnpla3"), designs, strict=True):
        assert design.split("_q")[0] in src[idx].replace("\\", "")
        h = sub.iloc[0]
        vals = [
            h.q_cycle_rank,
            h.delta_q,
            h.prec_mean_anchor_var_pp2,
            h.prec_max_pair_var_pp2,
            h.bridge_mean_leverage_h,
        ]
        for f in sub.itertuples():
            vals.extend(
                [
                    f.source_offset_mae_pp,
                    f.source_offset_mcse_pp,
                    f.bridge_cell_mean_abs_resid_pp,
                ]
            )
        row(
            idx,
            design,
            "q dq anchor max_pair h mae0 se0 res0 mae3 se3 res3 mae6 se6 res6",
            vals,
            mc,
        )

    dup = "cmsirnadb_43078_duplicate_forensic.json"
    dups = read(E / dup)
    k1, k4, control = table("dups")
    for idx, j in [(k1, 0), (k4, 3)]:
        f = dups["stratified"][j]
        row(
            idx,
            "K" + str(j + 1),
            "patent_pairs keys rows pct",
            [
                f[k]
                for k in [
                    "cross_patent_source_pairs",
                    "unique_duplicate_keys",
                    "participating_rows",
                    "participating_rows_pct",
                ]
            ],
            dup,
            2,
            5,
        )
    counts = re.findall(r"\((\d+)\)", src[k4].split("&")[-1])
    counts += re.findall(r"=([0-9]+)", src[control].split("&")[1])
    for i, (token, f) in enumerate(zip(counts, dups["pair_forensics"], strict=True)):
        add(
            k4 if i < 2 else control,
            f["pair"],
            "K4",
            f["shared_full_duplex_mod_conc_y_keys"],
            token,
            dup,
        )
    row(
        control,
        "PNPLA3",
        "K1",
        [dups["pair_forensics"][2]["shared_unique_clean_aseq_ge15"]],
        dup,
        3,
        4,
    )

    arms = table("audit_3arm")
    exp = "exp1_controlled_audit_intervention"
    ridge = read(E / (exp + ".json"))
    seeds = pd.read_csv(E / (exp + "_seeds.csv"))
    for idx, name in zip(arms[:3], ("macro", "row", "medae"), strict=True):
        key = "delta_" + name + "_b2_minus_b1"
        matched = seeds.loc[seeds.arm == "Matched_removal_row", key]
        m, sd = matched.mean(), matched.std()
        o, p = ridge["arm_original"][key], ridge["arm_purged"][key]
        row(
            idx,
            "B2-B1 " + name,
            "orig match sd_m purged total increment sd_inc control",
            [o, m, sd, p, p - o, p - m, sd, m - o],
            exp + ".json + _seeds.csv",
            2,
        )

    neural = read(X / A)
    for i, name in enumerate(["M1_minus_B4", "B4_minus_B3", "M1_minus_B3"]):
        for j, metric in enumerate(["macro", "row_w", "medae"]):
            idx = arms[3 + 3 * i + j]
            assert name.replace("_minus_", "$-$") in src[idx]
            d = neural[name][metric]
            vals = [
                d[arm][k]
                for arm in ("original", "matched", "purged")
                for k in ("mean", "sd")
            ]
            v = d["B_matched"]
            np.testing.assert_allclose(
                v["ci95"], v["mean"] + np.array([-1, 1]) * q * v["sd"] / 3
            )
            vals.extend(
                [d["B_purge"]["mean"], v["mean"], *v["ci95"], d["B_size"]["mean"]]
            )
            row(
                idx,
                name + " " + metric,
                "orig sd_o match sd_m purged sd_p total increment lo hi control",
                vals,
                A,
                2,
            )

    five = ["B3", "B4", "M3", "M2", "M1"]
    for idx, name in zip(table("all5_ranks"), five, strict=True):
        assert name in src[idx].split("&")[0]
        vals = []
        for key in [
            "primary_mae_mean",
            "row_weighted_mae_mean",
            "cluster_macro_mae_mean",
        ]:
            score = models[name][key]
            vals.extend([score, 1 + sum(models[m][key] < score for m in five)])
        row(
            idx,
            name,
            "family rank_f row rank_r cluster rank_c",
            vals,
            SAP,
            scope="new",
        )

    gate3 = table("gate3")
    for i, comp in enumerate(["B4", "M3", "B3", "M2"]):
        idx = gate3[i]
        name = "M1_minus_" + comp
        assert comp in src[idx].split("&")[0]
        f = tr1["contrasts"][name]
        vals = [
            f[k]
            for k in (
                "mean_diff_pp",
                "simultaneous_95_ci_lo_pp",
                "simultaneous_95_ci_hi_pp",
            )
        ]
        seeds = np.array(list(f["per_seed_diffs_pp"].values()))
        half = q * seeds.std(ddof=1) / 3
        np.testing.assert_allclose(
            vals, seeds.mean() + np.array([0, -half, half]), atol=1e-9
        )
        bs = f["sensitivity_20k_boot_95_ci"]
        widths = [np.diff(bs[n])[0] for n in ("seed_only", "group_only", "crossed")]
        fields = "mean lo hi"
        if i < 3:
            fields += " row"
            vals.append(f["row_weighted_mean_diff_pp"])
        if i == 0:
            fields += " cluster lo_c hi_c"
            vals.extend(triple(primary[0]["by_weighting"][1]["interval"]))
        if i < 3:
            fields += " MedAE"
            vals.append(models["M1"]["medae_mean"] - models[comp]["medae_mean"])
        if i < 2:
            fields += " seed_width family_width ratio crossed_width"
            vals.extend([widths[0], widths[1], widths[1] / widths[0], widths[2]])
        if i == 2:
            fields += " crossed_lo crossed_hi"
            vals.extend(bs["crossed"])
        row(
            idx,
            name,
            fields,
            vals,
            SAP + (" + " + PKG if i == 0 else ""),
            stop=5 if i == 3 else None,
        )
    det = "diagnostics_summary.json"
    ridge = read(U / det)["covariance_identity"]["B2_minus_B1_deterministic"]
    for field, col in [("macro", 1), ("row_w", 2), ("cov_over_nbar", 5)]:
        (token,) = re.findall(r"[-+]\d\.\d{4}", src[gate3[4]].split("&")[col])
        add(gate3[4], "B2-B1", field, ridge[field], token, det)

    ext_uni_file = "v120_out/ext_b_all5_unified_replay.json"
    ext_uni = read(E / ext_uni_file)
    ext_models = ext_uni["models_disjoint"]
    (capidx,) = [
        i for i, s in enumerate(src) if "target median MAE" in s and r"\caption" in s
    ]
    caption = src[capidx]
    med = re.search(r"target median MAE.*?(\d+\.\d+)", caption)[1]
    ensembles = re.findall(
        r"(\d+\.\d+)",
        caption.split("ensemble affine reference")[1].split(").")[0],
    )
    assert len(ensembles) == 5
    full_names = [
        ("M2", "M2_ModGNN_NoMod"),
        ("M1", "M1_ModGNN_Full"),
        ("B4", "B4_Pos1D_SeqMod"),
        ("B3", "B3_MLP_SeqMod"),
        ("M3", "M3_ModGNN_NoCrossEdge"),
    ]
    for idx, (model, full_key), ens in zip(
        table("extb"), full_names, ensembles, strict=True
    ):
        assert model in src[idx].split("&")[0]
        f = ext_models[full_key]
        src_name = ext_uni_file
        keys = (
            "zero_shot_Ah_mean zero_shot_Ah_sd zero_shot_tau_b_mean perfit_raw_mae_mean "
            "perfit_raw_mae_sd perfit_shift_mae_mean perfit_shift_mae_sd perfit_affine_mae_mean "
            "perfit_affine_mae_sd perfit_G_calibration_mean perfit_G_predictive_mean"
        ).split()
        tokens = numbers(" ".join(src[idx].split("&")[1:]))
        posthoc = model in {"B3", "M3"}
        for key, token in zip(keys, tokens, strict=True):
            if posthoc:
                sc = "v120"
            else:
                sc = "new" if key in {"perfit_shift_mae_sd", "perfit_affine_mae_sd"} else "core"
            add(idx, model, key, f[key], token, src_name, sc)
        if not posthoc:
            add(
                capidx,
                model,
                "supervised_median_mae",
                ext_uni["target_median_mae_disjoint_pp"],
                med,
                src_name,
            )
        add(
            capidx,
            model,
            "ensemble_affine",
            f["ensemble_affine_mae"],
            ens,
            src_name,
            "v120" if posthoc else "new",
        )

    for j, idx in enumerate(table("track2_s1")):
        f = t2[[0, 2][j]]
        first = triple(f["contrast"]["interval"])
        ref = primary[0] if j == 0 else secondary[0]["analyses"][0]
        (omit,) = [w for w in f["leave_one_family_out"] if w["deleted"] == "FAM_10"]
        vals = [
            *(first[:1] if j == 0 else first),
            *triple(omit),
            *triple(ref["contrast"]["interval"]),
        ]
        row(
            idx,
            f["contrast"]["comparator"],
            "T2 " + ("lo hi " if j else "") + "del10 lo_del hi_del T1 lo_ref hi_ref",
            vals,
            PKG,
        )

    v120 = "v120_out/v120_cpu_diagnostics_and_a2.json"
    V = read(E / v120)
    cyc = "cmsirnadb_13genes_cycle_rank.csv"
    g = pd.read_csv(E / cyc)
    g = g[(g.scope_filter == "all_dosed") & (g.scope != "ALL_13_GENES") & (g.K_components > 1)]
    for idx, f in zip(table("anchors"), g.itertuples(), strict=True):
        name = f.scope.split(":")[1]
        assert name in src[idx].split("&")[0]
        assert f.q_cycle_rank == f.E_cells - f.I_patents - f.J_doses + f.K_components
        assert f.min_bridges_K_minus_1 == f.K_components - 1
        vals = [f.I_patents, f.J_doses, f.E_cells, f.K_components, f.q_cycle_rank,
                f.min_bridges_K_minus_1]
        row(idx, name, "I J E K q anchors", vals, cyc, scope="v120")

    grid = {r["tau2"].split()[0]: r for r in V["a2_eb_spec_curve"]["grid"]}
    np.testing.assert_allclose(
        [grid[k][f] for k in ("inf", "0") for f in ("M1_B4", "M1_B4_t8_lo", "M1_B4_t8_hi")],
        [*triple(primary[0]["contrast"]["interval"]),
         *triple(next(b for b in primary[0]["by_weighting"] if b["weighting"] == "row")["interval"])],
        atol=5e-5,
    )
    for idx, k in zip(table("eb"), ["0", "0.01", "0.051497", "0.25", "0.5", "1", "5", "inf"],
                      strict=True):
        r = grid[k]
        vals = [k if k == "inf" else float(k)] + [
            r[f] for f in ("s_FAM10_pct", "Lambda_10", "M1_B4", "M1_B4_t8_lo", "M1_B4_t8_hi",
                           "FamBootW_B4", "M1_M3", "M1_M3_t8_lo", "M1_M3_t8_hi", "FamBootW_M3")
        ]
        row(idx, "tau2=" + k, "tau2 s10 lam10 b4 lo hi wfb m3 lo hi wfb", vals, v120,
            start=0, scope="v120")

    exp = "exp1_controlled_audit_intervention"
    arms_json = read(E / (exp + ".json"))
    seed_rows = pd.read_csv(E / (exp + "_seeds.csv"))
    for idx, (key, f), name in zip(table("ridge_t19"), V["ridge_20seed_t19"].items(),
                                   ("macro", "row", "medae"), strict=True):
        col = "delta_" + name + "_b2_minus_b1"
        matched = seed_rows.loc[seed_rows.arm == "Matched_removal_row", col]
        half = t.ppf(0.975, matched.size - 1) * matched.std() / np.sqrt(matched.size)
        increment = arms_json["arm_purged"][col] - matched.mean()
        assert f["n_seeds"] == matched.size == 20 and abs(f["t19_975"] - t.ppf(0.975, 19)) < 5e-7
        np.testing.assert_allclose(
            [f["B_matched_mean"], f["sd"], f["ci95_lo"], f["ci95_hi"]],
            [increment, matched.std(), increment - half, increment + half], atol=1e-4,
        )
        vals = [f["B_matched_mean"], f["sd"], f["ci95_lo"], f["ci95_hi"]]
        row(idx, key, "mean sd lo hi", vals, v120 + " + " + exp, scope="v120")

    for idx, r in zip(table("seeds"), V["nine_paired_seeds_track1"], strict=True):
        for k in ("M1_minus_B4", "M1_minus_M3"):
            assert abs(tr1["contrasts"][k]["per_seed_diffs_pp"][str(r["seed"])] - r[k]) < 5e-5
        vals = [r["seed"], r["M1_minus_B4"], r["M1_minus_M3"]]
        row(idx, r["seed"], "seed b4 m3", vals, v120 + " + " + SAP, start=0, scope="v120")

    fw = "v120_out/pnpla3_ftest_rejection_rates.json"
    FW = read(E / fw)
    assert FW["source_stream"]["regenerated_byte_for_byte"] and FW["n_rep"] == 200
    assert FW["alpha"] == 0.05 and FW["source_stream"]["archived_table"].endswith(mc)
    for idx, f in zip(table("pnpla3_ftest"), FW["designs"], strict=True):
        assert f["design"].split("_q")[0] in src[idx].replace("\\", "")
        assert f["q"] == int(sim.loc[sim.design == f["design"], "q_cycle_rank"].iloc[0])
        a, b = f["rates"]["all_cell_eta"], f["rates"]["bridge_only_eta"]
        vals = [f["df_within"], a["0"]["rate"], a["3"]["rate"], a["6"]["rate"]]
        vals += [b["3"]["rate"], b["6"]["rate"]] if b else ["NA", "NA"]
        row(idx, f["design"], "df size all3 all6 br3 br6", vals, fw, scope="v120")

    for idx, f in zip(table("pnpla3_gls"), FW["gls_batch_aware_sensitivity"]["designs"], strict=True):
        assert f["design"].split("_q")[0] in src[idx].replace("\\", "")
        a, b = f["rates"]["all_cell_eta"], f["rates"]["bridge_only_eta"]
        vals = [f["q"], a["0"]["rate"], a["3"]["rate"], a["6"]["rate"]]
        vals += [b["3"]["rate"], b["6"]["rate"]] if b else ["NA", "NA"]
        row(idx, f["design"], "q size all3 all6 br3 br6", vals, fw, scope="v122")

    boot = ext_uni["paired_15mer_component_bootstrap"]["contrasts"]
    loso = ext_uni["leave_one_stratum_out_disjoint"]
    assert len(loso) == 11 and set(loso) == set(ext_uni["strata_names"])
    with np.load((E / ext_uni_file).with_name(ext_uni["vectors_archive"])) as vec:
        dropped = vec["stratum_id_disj"] == list(vec["strata_names"]).index("hsieh")
        y = vec["y_all"][vec["disjoint_mask"]][dropped]
        i, j = np.where(y[:, None] > y[None, :])
        scores = vec["preds_all"][:, :, vec["disjoint_mask"]][:, :, dropped]
        wins = (scores[:, :, i] > scores[:, :, j]) + 0.5 * (scores[:, :, i] == scores[:, :, j])
        ah = dict(zip(vec["model_names"], wins.mean(axis=(1, 2)), strict=True))
    delta = ah["M2_ModGNN_NoMod"] - ah["B3_MLP_SeqMod"]
    expected = (len(loso) * boot["M2_minus_B3"]["Ah_diff_point"] - delta) / (len(loso) - 1)
    np.testing.assert_allclose(loso["hsieh"]["M2_minus_B3"]["Ah_diff"], expected, rtol=0, atol=1e-12)
    for idx, ckey in zip(
        table("extb_boot"),
        ("M2_minus_M1", "M2_minus_B3", "M2_minus_B4", "M1_minus_B4"),
        strict=True,
    ):
        assert ckey.replace("_minus_", " $-$ ") in src[idx]
        bc = boot[ckey]
        ah_loso = [v[ckey]["Ah_diff"] for v in loso.values()]
        aff_loso = [v[ckey]["affine_mae_diff_pp"] for v in loso.values()]
        assert all(x > 0 for x in ah_loso) and all(x < 0 for x in aff_loso)
        vals = [
            bc["Ah_diff_point"], *bc["Ah_boot_ci95"], min(ah_loso), max(ah_loso),
            bc["affine_mae_diff_point_pp"], *bc["affine_mae_boot_ci95_pp"], min(aff_loso), max(aff_loso),
        ]
        row(
            idx,
            ckey,
            "ah ah_lo ah_hi loso_ah_lo loso_ah_hi aff aff_lo aff_hi loso_aff_lo loso_aff_hi",
            vals,
            ext_uni_file,
            scope="v122",
        )

    # Supplementary Table S12: Zero-training third-party estimand audit on siRBench v4 baselines-v1
    baseline_file = "v120_out/plan_a_sirbench_baselines_v1_audit.json"
    baseline = read(E / baseline_file)["panels"]["grouped__test"]
    baseline_order = [
        "iscore_2007_calibrated",
        "guide_thermodynamic_ridge",
        "iscore_2007_fixed",
        "guide_ridge",
        "thermodynamic_ridge",
        "uitei_sidirect_calibrated",
        "training_mean",
    ]
    baseline_metrics = [
        "equal_row_mae_pp",
        "equal_source_mae_pp",
        "equal_cluster_mae_pp",
        "row_medae_pp",
        "within_source_Ah",
    ]
    baseline_ranks = {
        m: {entry["tool"]: entry["rank"] for entry in baseline["rankings"][m]}
        for m in baseline_metrics
    }
    for idx, tool in zip(table("sirbench_thirdparty"), baseline_order, strict=True):
        assert tool.replace("_", r"\_") in src[idx].split("&")[0], (idx + 1, tool, src[idx])
        t_rec = baseline["tools"][tool]
        vals = []
        for m in baseline_metrics:
            vals.extend([t_rec[m], baseline_ranks[m][tool]])
        row(
            idx,
            tool,
            "eq_row rk_row eq_src rk_src eq_clust rk_clust medae rk_medae ah rk_ah",
            vals,
            baseline_file,
            scope="v125",
        )

    # Supplementary Table S13: Post-hoc representation (Arm A) and ukey-mean (Arm B) contrasts
    ae2_file = "v120_out/ae2_posthoc_sensitivity_4080.json"
    AE2 = read(E / ae2_file)
    assert AE2["status"] == "complete" and AE2["forensic_census"]["n_roster"] == 31138
    replay_specs = [
        ("arm_a_repr_fix_locked_y", "M1_minus_B4", "Arm~A: \\texttt{M1 $-$ B4}"),
        ("arm_a_repr_fix_locked_y", "M1_minus_M3", "Arm~A: \\texttt{M1 $-$ M3}"),
        ("arm_a_repr_fix_locked_y", "M1_minus_M2", "Arm~A: \\texttt{M1 $-$ M2}"),
        ("arm_b_repr_fix_ukey_mean_y", "M1_minus_B4", "Arm~B: \\texttt{M1 $-$ B4}"),
        ("arm_b_repr_fix_ukey_mean_y", "M1_minus_M3", "Arm~B: \\texttt{M1 $-$ M3}"),
    ]
    for idx, (arm_k, ckey, marker) in zip(table("ae2_posthoc"), replay_specs, strict=True):
        assert marker in src[idx], (idx + 1, marker, src[idx])
        c = AE2["arms"][arm_k]["contrasts"][ckey]
        ef = c["equal_family"]
        vals = [
            ef["mean_delta_pp"], ef["sim95_ci_lo"], ef["sim95_ci_hi"],
            c["lofo_no_fam10"]["mean_delta_pp"],
            c["fam10_only"]["mean_delta_pp"],
            c["fam06_only"]["mean_delta_pp"],
            c["equal_row"]["mean_delta_pp"],
            c["equal_cluster"]["mean_delta_pp"],
            c["eb_tau051"]["mean_delta_pp"],
        ]
        row(
            idx,
            f"{arm_k}:{ckey}",
            "ef ef_lo ef_hi lofo_no10 fam10 fam06 er ec eb",
            vals,
            ae2_file,
            scope="v126",
        )

    # Table S20 uses single rounding from replayed OOF means. A four-decimal
    # summary can cross a three-decimal rounding boundary (Arm A, M3, row).
    replay_file = ROOT / "reviewer/v127/ranks.csv"
    means = pd.read_csv(replay_file).query("panel == 'all'")
    assert len(means) == 27 and not means.duplicated(["arm", "weight", "model"]).any()
    means = means.set_index(["arm", "weight", "model"])
    summary = read(E / "v120_out/ae2_posthoc_v127_summary.json")["arms"]
    arms = {"A": summary["arm_a_repr_fix_locked_y"], "B": summary["arm_b_repr_fix_ukey_mean_y"]}
    order = ["B3", "B4", "M3", "M2", "M1"]
    names = {k[:2]: k for k in arms["A"]["models"]}
    assert set(names) == set(order)
    assert set(arms["B"]["models"]) == {names[k] for k in order if k != "M2"}
    for idx, short in zip(table("locked_vs_repaired"), order, strict=True):
        model = names[short]
        assert short in src[idx].split("&")[0]
        vals, fields = [], []
        for arm, data in arms.items():
            if model not in data["models"]:
                assert src[idx].count("---") == 3
                continue
            for key, suffix in (("equal_family", "fam"), ("equal_row", "row"), ("equal_cluster", "clu")):
                estimate = means.loc[(arm, key, model)]
                metric = key + "_mae_mean"
                value = float(estimate.mean_mae_pp)
                rank = int(estimate.rank_of_mean)
                assert round(value, 4) == data["models"][model][metric]
                assert rank == data["rankings"][metric].index(model) + 1
                tag = arm.lower() + "_" + suffix
                vals.extend([value, rank])
                fields.extend([tag, tag + "_rk"])
        row(idx, short, " ".join(fields), vals, "reviewer/v127/ranks.csv", scope="v127")

    # Supplementary Table S15: Gate 2 three-arm absolute MAE/MedAE (Ridge + Neural)
    gate2_abs = table("gate2_abs")
    exp = "exp1_controlled_audit_intervention"
    ridge_j = read(E / (exp + ".json"))
    ridge_s = pd.read_csv(E / (exp + "_seeds.csv"))
    ridge_m = ridge_s.loc[ridge_s.arm == "Matched_removal_row"]
    for i, (mname, pref) in enumerate((("B1", "b1"), ("B2", "b2"))):
        for j, (metric, suf) in enumerate((("macro", "macro_mae"), ("row", "row_mae"), ("medae", "medae"))):
            idx = gate2_abs[3 * i + j]
            col = f"{pref}_{suf}"
            row(
                idx,
                f"Ridge {mname} {metric}",
                "orig match sd_m purged",
                [
                    ridge_j["arm_original"][col],
                    ridge_m[col].mean(),
                    ridge_m[col].std(),
                    ridge_j["arm_purged"][col],
                ],
                exp + ".json + _seeds.csv",
                2,
                scope="v1210",
            )

    oof = pd.read_csv(
        U / "stage5_oof_predictions.csv.gz",
        usecols=["track", "model", "seed", "fold", "row_idx", "family_id", "y_true", "y_pred"],
    )
    if len(oof) != 2_989_248 or oof.model.str.startswith(("B0_", "B1_", "B2_")).sum() != 186_828:
        raise ValueError("Figure S1: unexpected OOF archive composition")
    oof = oof[oof.track == "s5_leave_family"]
    if len(oof) != 1_494_624:
        raise ValueError("Unexpected Track 1 row count")
    ref_meta = (
        oof[(oof.model == "B3_MLP_SeqMod") & (oof.seed == 101)]
        .sort_values("row_idx")
        .reset_index(drop=True)
    )
    if not np.array_equal(ref_meta.row_idx, np.arange(31_138)):
        raise ValueError("S15: unexpected Track 1 row index")
    fold_indices = {f: set(ref_meta.loc[ref_meta.fold == f, "row_idx"]) for f in range(5)}
    y_true_arr = ref_meta["y_true"].to_numpy()
    fam_codes, _ = pd.factorize(ref_meta["family_id"])
    n_fams = int(fam_codes.max()) + 1
    fam_counts = np.bincount(fam_codes, minlength=n_fams).astype(float)
    prime_seeds = [101, 103, 107, 109, 113, 127, 131, 137, 139]

    def _score_abs(abs_err):
        fam_mae = (np.bincount(fam_codes, weights=abs_err, minlength=n_fams) / fam_counts).mean()
        return float(fam_mae), float(abs_err.mean()), float(np.median(abs_err))

    for i, model_name in enumerate(("B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M1_ModGNN_Full")):
        arm_stats = {}
        for arm_dir in ("ext_a_original", "ext_a_matched"):
            per_seed = []
            for s in prime_seeds:
                pred_arr = np.full(len(y_true_arr), np.nan)
                for f in range(5):
                    record = read(X / arm_dir / model_name / f"fold_{f}" / f"seed_{s}" / "preds.json")
                    d = record["preds"]
                    if ((record["model"], record["fold"], record["seed"]) != (model_name, f, s)
                            or len(d) != len(fold_indices[f]) or set(map(int, d)) != fold_indices[f]):
                        raise ValueError(f"S15: wrong fold support for {arm_dir}/{model_name}/{f}/{s}")
                    for k, v in d.items():
                        pred_arr[int(k)] = float(v)
                per_seed.append(_score_abs(np.abs(pred_arr - y_true_arr)))
            arr = np.asarray(per_seed)
            arm_stats[arm_dir] = (arr.mean(axis=0), arr.std(axis=0, ddof=1))
        purg_sub = oof[oof.model == model_name]
        per_seed_p = []
        for s in prime_seeds:
            sub = purg_sub[purg_sub.seed == s].sort_values("row_idx")
            for key in ("row_idx", "fold", "family_id", "y_true"):
                if not np.array_equal(sub[key], ref_meta[key]):
                    raise ValueError(f"S15: {key} mismatch for {model_name}/{s}")
            per_seed_p.append(_score_abs(np.abs(sub["y_pred"].to_numpy() - y_true_arr)))
        arr_p = np.asarray(per_seed_p)
        arm_stats["purged"] = (arr_p.mean(axis=0), arr_p.std(axis=0, ddof=1))
        for j, metric in enumerate(("macro", "row", "medae")):
            idx = gate2_abs[6 + 3 * i + j]
            vals = [
                arm_stats["ext_a_original"][0][j], arm_stats["ext_a_original"][1][j],
                arm_stats["ext_a_matched"][0][j], arm_stats["ext_a_matched"][1][j],
                arm_stats["purged"][0][j], arm_stats["purged"][1][j],
            ]
            row(
                idx,
                f"{model_name} {metric}",
                "orig sd_o match sd_m purged sd_p",
                vals,
                "ext_a_original + ext_a_matched + stage5_oof_predictions.csv.gz",
                2,
                scope="v1210",
            )

    return pd.DataFrame(rows)


def _canonical_bytes(path: Path) -> bytes:
    """Return raw bytes, normalizing CRLF to LF for text files on Windows checkouts."""
    raw = path.read_bytes()
    if path.suffix.lower() in {".json", ".csv", ".tsv", ".txt", ".md", ".py", ".tex"} and b"\r\n" in raw:
        return raw.replace(b"\r\n", b"\n")
    return raw


def verify_manifest():
    with (ROOT / "reviewer/v127/manifest.csv").open(encoding="utf-8") as fh:
        entries = list(csv.DictReader(fh))
    keys = [e["key"] for e in entries]
    if len(set(keys)) != len(keys) or len(entries) != 39:
        raise SystemExit("Unexpected Table S14 manifest size or duplicate keys")
    crlf_normalized = 0
    for entry in entries:
        path = ROOT / entry["path_from_multi_source_regression"]
        raw = path.read_bytes()
        expected_bytes = int(entry["bytes"])
        expected_sha = entry["sha256"]
        if len(raw) == expected_bytes and hashlib.sha256(raw).hexdigest() == expected_sha:
            continue
        norm = _canonical_bytes(path)
        if len(norm) == expected_bytes and hashlib.sha256(norm).hexdigest() == expected_sha:
            crlf_normalized += 1
            continue
        raise SystemExit(f"Manifest mismatch for {entry['key']} ({path.name})")
    note = f" ({crlf_normalized} Windows CRLF normalized)" if crlf_normalized else ""
    print(f"Table S14 manifest: {len(entries)} files verified{note}")

    # S15 uses 270 individual prediction files outside the 39-file release list.
    # Hash ordered relative paths and file digests so a swap or omission is detected.
    for arm, expected in (
        ("ext_a_original", "c015fa9bc9429f83ea27a3a94c7d1d7661b3713f700caecbd44d9b21d76899ff"),
        ("ext_a_matched", "80c21ef2051647e2e3e240fd315950316783d63baf7cef20e9a9bf55df979adf"),
    ):
        files = sorted((X / arm).glob("*/fold_*/seed_*/preds.json"))
        lines = (f"{p.relative_to(X).as_posix()} {hashlib.sha256(_canonical_bytes(p)).hexdigest()}\n"
                 for p in files)
        if len(files) != 135 or hashlib.sha256("".join(lines).encode()).hexdigest() != expected:
            raise SystemExit(f"Table S15: file count or digest mismatch for {arm}")
    print("Table S15: 270 fold prediction files verified")


def verify_ledger(ledger):
    # Avoid comparing machine-dependent last bits of unrounded floating-point values.
    fields = ["scope", "table", "tex_line", "row", "field", "printed", "result", "source"]
    path = ROOT / "reviewer/table-ledger-v127.csv"
    saved = pd.read_csv(path, dtype=str, keep_default_na=False)
    if saved[fields].values.tolist() != ledger[fields].astype(str).values.tolist():
        raise SystemExit("Stale table ledger. Regenerate with --strict --csv reviewer/table-ledger-v127.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled (omit -O)")
    ledger = reconcile(args.tex)
    print(ledger.groupby(["scope", "table", "result"]).size().to_string())
    flags = ledger[ledger.result != "match"]
    print(flags.to_string(index=False) if len(flags) else "No differences.")
    got = ledger.scope.value_counts().to_dict()
    valid_layouts = [
        {"core": 300, "new": 39, "v120": 223, "v122": 70, "v125": 70, "v126": 45, "v127": 54, "v1210": 78},
    ]
    if got not in valid_layouts:
        raise SystemExit(f"Table layout changed: got {got}")
    if args.strict and not flags.empty:
        raise SystemExit("Numerical discrepancies. See ledger.")
    if args.strict:
        verify_manifest()
        if not args.csv and args.tex.resolve() == TEX.resolve():
            verify_ledger(ledger)
    if args.csv:
        ledger.to_csv(args.csv, index=False)
    print(f"{len(ledger) - len(flags)}/{len(ledger)} numerical entries matched")
