#!/usr/bin/env python3
"""Verify structural and numerical integrity of APSIDAL v0.16.0 benchmarks/numbers.json.

This script checks the packaged provenance JSON for non-finite values, schema
fields, and invariant counts. Re-running the full benchmark suite from scratch
requires downloading the public GRCh38 datasets listed in README.md (1000 Genomes
30x NYGC phased VCFs, GWAS Catalog harmonized summary statistics, eQTL Catalogue
GTEx v8, and GENCODE v47) alongside external R/CLI tools (susieR 0.14.2,
coloc 5.2.3, FINEMAP 1.4.2, and CARMA 1.0).

Usage:
    python3 benchmarks/verify_numbers.py benchmarks/numbers.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {tok}")


def verify_numbers(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_nonfinite)
    assert data["package"] == "apsidal"
    assert data["version"] == "0.17.0"
    assert data["base_version"] == "0.14.1"
    assert data["dev_odd"]["n_cases"] == 1073
    assert data["blind_even"]["n_cases"] == 1073
    for _sk in ("blind_v2", "blind_v3", "blind_v4", "blind_v5", "blind_v6", "blind_v7"):
        assert data[_sk]["n_cases"] == 1073
    assert data["diagnostics"]["nan_count"] == 0
    assert data["diagnostics"]["inf_count"] == 0
    assert data["verification"]["v040_open_kept_cliffs_count"] == 10
    assert data["diagnostics"]["version"] == "0.16.0"
    assert data["verification"]["v011_open_kept_cliffs_count"] == 33
    qs = data["verification"]["v011_quality_sprint"]
    assert qs["open_sensitive_constants_count"] == 33
    assert qs["ast_literal_count"] == 5648
    assert qs["pytest_native_passed"] == 206
    assert qs["pytest_pure_python_passed"] == 205
    assert data["verification"]["v040_twin_reference_with_a_res"]["max_abs_pip_diff"] <= 1e-11
    assert sum(x["fp"] for x in data["verification"]["v040_structureless_gaussian_nulls"].values()) == 0
    assert data["verification"]["v040_synthetic_null_total_8splits_2400"]["v040"] == 21
    assert data["verification"]["v040_s5c_8splits_400"]["v040_total"] == 1
    assert data["verification"]["v040_both_orders_100"]["fp"] == 0
    assert data["verification"]["v041_open_kept_cliffs_count"] == 11
    assert data["verification"]["v041_twin_reference_with_a_res"]["max_abs_pip_diff"] <= 1e-11
    assert sum(x["fp"] for x in data["verification"]["v041_structureless_gaussian_nulls"].values()) == 0
    assert data["verification"]["v041_synthetic_null_total_8splits_2400"]["v041"] == 21
    assert data["verification"]["v041_s5c_8splits_400"]["v041_total"] == 0
    assert data["verification"]["v041_both_orders_100"]["fp"] == 0
    assert data["verification"]["v010_open_kept_cliffs_count"] == 24
    assert data["verification"]["v010_twin_reference_with_a_res"]["max_abs_pip_diff"] <= 1e-11
    assert sum(x["fp"] for x in data["verification"]["v010_structureless_gaussian_nulls"].values()) == 0
    assert data["verification"]["v010_synthetic_null_total_8splits_2400"]["v010"] == 20
    assert data["verification"]["v010_s5c_8splits_400"]["v010_total"] == 0
    assert data["verification"]["v010_both_orders_100"]["fp"] == 0
    assert data["verification"]["v030_twin_reference_max_abs_pip_diff"] <= 1e-11
    assert data["verification"]["v030_both_orders_coloc_null_100"]["fp"] == 0
    assert data["verification"]["v030_synthetic_null_total_8splits_2400"]["v030"] == 28
    assert data["verification"]["v030_real_gwas_null_total_117"]["v030"] == 0

    readme_p = path.resolve().parent.parent / "README.md"
    if readme_p.is_file():
        rd_txt = readme_p.read_text()
        adj2 = data["verification"]["v010_adj2_spikes_480"]["v010"]
        m2_tot = int(adj2["matched_same_120"]) + int(adj2["matched_opp_120"])
        oos_same = int(adj2["oos_same_120"])
        assert m2_tot == 30 and oos_same == 94
        import re as _re
        bt_nums = [m.group(0) for m in _re.finditer(r"`[0-9][0-9.,eE+/\-]*`", rd_txt)]
        assert not bt_nums, f"README contains backticked numbers: {bt_nums}"
    v14 = data["verification"]["v014_exact_alias_householder"]
    assert v14["open_sensitive_constants_count"] == 33
    assert v14["net_new_cliff_constants"] == 0
    assert v14["new_behavioral_constants"] == 0
    assert v14["ast_literal_count"] == 5686
    assert v14["open_eval_same_vm_3x_1t"]["primary_metrics_identical"] is True
    assert v14["open_eval_same_vm_3x_1t"]["true_nulls_150_fp"] == 0
    assert v14["four_split_pooled_parity"]["all_families_identical_to_v011"] is True
    assert v14["paired_nulls"]["h012_120_v014_fp"] == 0
    assert v14["paired_nulls"]["nullov_500_v014_fp"] == 0
    assert v14["paired_nulls"]["spikes_200_v014_fp"] == 0
    assert v14["paired_nulls"]["role_swap_100_v014_fp"] == 0
    v141 = data["verification"]["v0141_float64_alias_fix"]
    assert v141["open_sensitive_constants_count"] == 33
    assert v141["net_new_cliff_constants"] == 0
    assert v141["ast_literal_count"] == 5695
    assert v141["open_eval_same_vm_3x_1t"]["primary_metrics_identical"] is True
    assert v141["corrcoef_p1400_flip03_same_vm_3x_1t"]["v0140_alias_active"] is False
    assert v141["corrcoef_p1400_flip03_same_vm_3x_1t"]["v0141_alias_active"] is True
    assert v141["corrcoef_p1400_flip03_same_vm_3x_1t"]["max_dpip_vs_v0140"] == 0.0
    v160 = data["verification"]["v0160_unified_engine"]
    assert v160["src_loc_v0160"] == 13122
    assert v160["open_sensitive_constants_count"] == 8
    assert v160["ast_literal_count"] == 3960
    assert v160["pytest_native_passed"] == 115
    assert v160["pytest_pure_python_passed"] == 112
    assert v160["twin_reference_groups_passed"] == 16
    assert v160["c3_sweep_null_fp"] == 0
    assert v160["open_eval_same_vm_3x_1t"]["true_nulls_150_fp"] == 0
    assert v160["four_split_pooled_2292"]["s5_ae_pure_nulls_1000_fp"] == 0
    assert v160["coloc_540_and_nulls"]["total_h3_dumping_1250"] == 0
    assert v160["coloc_540_and_nulls"]["h012_120_h4_fp"] == 0
    assert v160["coloc_540_and_nulls"]["nullov_500_h4_fp"] == 0
    assert v160["coloc_540_and_nulls"]["spikes_200_h4_fp"] == 0
    assert v160["coloc_540_and_nulls"]["bg8_polygenic_30_h4_fp"] == 0
    assert v160["coloc_540_and_nulls"]["role_swap_real_100_fp"] == 0
    v17 = data["v0_17_0_insample_qtl"]
    assert v17["parity_vs_v0160_max_diff"] == 0.0
    assert v17["susieR_version"] == "0.14.2"
    assert v17["qtl_p2000_50genes_apsidal"]["auprc"] > v17["qtl_p2000_50genes_susieR"]["auprc"]
    assert v17["qtl_p2000_50genes_apsidal"]["cs_recall"] > v17["qtl_p2000_50genes_susieR"]["cs_recall"]
    assert v17["qtl_p2000_50genes_apsidal"]["min_cs_purity"] >= 0.5
    assert v17["qtl_nulls_150"]["perm_100"]["v0170_finemap_qtl"]["fp_cs"] == 0
    assert v17["qtl_nulls_150"]["t3_rankint_50"]["v0170_finemap_qtl"]["fp_cs"] == 0
    assert v17["dense_exact_ld_p600_10reps"]["K50"]["v0170_insample"]["recall"] > v17["dense_exact_ld_p600_10reps"]["K50"]["susieR_rss_L50"]["recall"]
    assert v17["dense_exact_ld_p600_10reps"]["K50"]["v0170_insample"]["min_cs_purity"] >= 0.5
    assert v17["inflated_nulls_100"]["var_1.6"]["v0170_insample"]["fp_cs"] == 0
    assert v17["inflated_nulls_100"]["var_2.0"]["v0170_insample"]["fp_cs"] == 0
    assert v17["panel_lw_1kg_50"]["nref_1000"]["v0170_panel_lw"]["null25_fp_cs"] == 0
    assert v17["c3_sweep_max_abs_delta_auprc"] < 0.02
    print(f"Verified {path} (v{data['version']}, dev_odd={data['dev_odd']['n_cases']}, blind_even={data['blind_even']['n_cases']})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify APSIDAL benchmark provenance JSON.")
    ap.add_argument("path", nargs="?", type=Path, default=Path(__file__).resolve().parent / "numbers.json")
    args = ap.parse_args()
    verify_numbers(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
