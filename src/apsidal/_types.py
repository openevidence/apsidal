"""Core result dataclasses and FinnGen / Open Targets exporters for APSIDAL."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np


class _SimpleTable:
    """Zero-dependency tabular fallback when pandas is not installed."""

    def __init__(self, data: dict[str, list[Any]]):
        self._data = data
        self.columns = list(data.keys())

    def __len__(self) -> int:
        return len(next(iter(self._data.values()))) if self._data else 0

    def __getitem__(self, key: str) -> list[Any]:
        return self._data[key]

    def to_dict(self) -> dict[str, list[Any]]:
        return dict(self._data)


@dataclass
class FineMapResult:
    """Output container for single-locus and multi-ancestry fine-mapping."""

    pip: np.ndarray
    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    lbf: np.ndarray
    lbf_variable: np.ndarray
    credible_sets: list[dict[str, Any]]
    prior_weights: np.ndarray
    beta_mean: np.ndarray
    sigma2: float
    s_mismatch: float
    tau2_inf: float
    outlier_prob: np.ndarray
    flip_prob: np.ndarray
    elbo: float
    converged: bool
    n_iter: int
    diagnostics: dict[str, Any] = field(default_factory=dict)
    variant_ids: list[str] | None = None
    se: np.ndarray | None = None  # standard errors per allele, if known: effects here are on the z-score scale, times se they are per allele
    withheld_credible_sets: list[dict[str, Any]] = field(default_factory=list)  # sets more probably part of a polygenic background than signals

    def _variant_id_list(self) -> list[str]:
        p = len(self.pip)
        if self.variant_ids is not None and len(self.variant_ids) == p:
            return [str(x) for x in self.variant_ids]
        return [f"var_{i}" for i in range(p)]

    def _cs_membership(self) -> np.ndarray:
        p = len(self.pip)
        cs_id = np.full(p, -1, dtype=np.int32)
        for l_idx, cs in enumerate(self.credible_sets, start=1):
            for j in cs.get("indices", cs.get("variants", [])):
                if 0 <= int(j) < p and cs_id[int(j)] < 0:
                    cs_id[int(j)] = l_idx
        return cs_id

    def _posterior_sd(self) -> np.ndarray:
        """Standard deviation of every effect, on the z-score scale."""
        pip = np.clip(self.pip, 0.0, 1.0)
        mean2 = self.beta_mean * self.beta_mean
        # An effect that is there with probability pip and has the mean beta_mean / pip then, known up to the sampling error of a z-score,
        # whose variance is 1, or 1 / M for the mean over M cohorts
        cohorts = max(len(self.diagnostics.get("beta_by_data", ())), 1)
        e2 = np.where(pip > 0.0, pip / cohorts + mean2 / np.where(pip > 0.0, pip, 1.0), 0.0)
        if self.alpha.size > 0 and self.mu2.shape == self.alpha.shape:
            e2 = np.maximum(e2, np.sum(self.alpha * self.mu2, axis=0))  # as the credible sets have it, which leave out rare signals
        return np.sqrt(np.maximum(e2 - mean2, 0.0))

    def _per_allele(self, se: Any = None) -> np.ndarray:
        """Factor from the z-score scale to effects per allele: the standard errors, or 1 if there are none (NaN where one is missing)."""
        p = len(self.pip)
        se = self.se if se is None else se
        if se is None:
            return np.ones(p, dtype=np.float64)
        s = np.asarray(se, dtype=np.float64)
        if s.shape != (p,):
            raise ValueError(f"se must be 1D of length {p}, got shape {s.shape}")
        return np.where(np.isfinite(s) & (s > 0.0), s, np.nan)

    def to_dataframe(self) -> Any:
        """Return a variant-level pandas DataFrame (or zero-dep table if pandas is unavailable). Effects are on the z-score scale."""
        vids = self._variant_id_list()
        cs_id = self._cs_membership()
        sd = self._posterior_sd()
        data = {
            "variant_id": vids,
            "pip": self.pip.tolist(),
            "beta_mean": self.beta_mean.tolist(),
            "beta_sd": sd.tolist(),
            "cs": cs_id.tolist(),
            "outlier_prob": self.outlier_prob.tolist(),
            "flip_prob": self.flip_prob.tolist(),
        }
        try:
            import pandas as pd  # type: ignore[import-not-found]
            return pd.DataFrame(data)
        except ImportError:
            return _SimpleTable(data)

    def to_finngen(
        self,
        prefix: str | os.PathLike[str],
        *,
        variants_meta: list[dict[str, Any]] | None = None,
        se: np.ndarray | None = None,
    ) -> dict[str, str]:
        """Write FinnGen finemapping-pipeline compatible `.snp` and `.cred` TSV files.

        mean and sd are per allele if the standard errors are known: from se, or from finemap() if it was given them. Otherwise they
        are on the z-score scale.
        """
        per_allele = self._per_allele(se)
        num = lambda v: f"{v:.6g}" if math.isfinite(v) else "NA"
        pfx = Path(prefix)
        pfx.parent.mkdir(parents=True, exist_ok=True)
        snp_path = Path(f"{pfx}.snp")
        cred_path = Path(f"{pfx}.cred")

        vids = self._variant_id_list()
        cs_id = self._cs_membership()
        sd = self._posterior_sd()
        p = len(self.pip)

        # Build FinnGen .snp TSV
        snp_lines = ["rsid\tchromosome\tposition\tallele1\tallele2\tprob\tcs\tmean\tsd\tlow_purity"]
        for j in range(p):
            vm = variants_meta[j] if (variants_meta is not None and j < len(variants_meta)) else {}
            ch = str(vm.get("chr", ""))
            pos = str(vm.get("pos", j))
            a1 = str(vm.get("ref", vm.get("a2", "")))
            a2 = str(vm.get("alt", vm.get("a1", "")))
            # Parse chr:pos:ref:alt if metadata absent
            if not ch and ":" in vids[j]:
                toks = vids[j].split(":")
                if len(toks) >= 4:
                    ch, pos, a1, a2 = toks[0], toks[1], toks[2], toks[3]
            lp_flag = "0"
            if cs_id[j] > 0:
                cs_obj = self.credible_sets[int(cs_id[j]) - 1]
                lp_flag = "1" if float(cs_obj.get("min_abs_corr", cs_obj.get("purity", 1.0))) < 0.5 else "0"
            snp_lines.append(
                f"{vids[j]}\t{ch}\t{pos}\t{a1}\t{a2}\t{float(self.pip[j]):.6g}\t{int(cs_id[j])}\t"
                f"{num(float(self.beta_mean[j] * per_allele[j]))}\t{num(float(sd[j] * per_allele[j]))}\t{lp_flag}"
            )
        snp_path.write_text("\n".join(snp_lines) + "\n", encoding="utf-8")

        # Build FinnGen .cred TSV
        cred_lines = ["cs\tcs_log10bf\tcs_min_r2\tcs_avg_r2\tcs_median_r2\tcs_size\tlead_rsid\tcoverage\tvariants"]
        for l_idx, cs in enumerate(self.credible_sets, start=1):
            ixs = [int(x) for x in cs.get("indices", cs.get("variants", []))]
            min_r = float(cs.get("min_abs_corr", cs.get("purity", 1.0)))
            avg_r = float(cs.get("mean_abs_corr", min_r))
            med_r = float(cs.get("median_abs_corr", min_r))
            l10bf = float(cs.get("cs_log10bf", float(self.lbf[l_idx - 1]) / math.log(10.0) if l_idx - 1 < len(self.lbf) else 0.0))
            lead_j = int(cs.get("lead", ixs[0] if ixs else 0))
            lead_rs = vids[lead_j] if 0 <= lead_j < p else f"var_{lead_j}"
            cs_vids = ",".join(vids[j] for j in ixs if 0 <= j < p)
            cred_lines.append(
                f"{l_idx}\t{l10bf:.6g}\t{min_r * min_r:.6g}\t{avg_r * avg_r:.6g}\t{med_r * med_r:.6g}\t"
                f"{len(ixs)}\t{lead_rs}\t{float(cs.get('coverage', 0.95)):.6g}\t{cs_vids}"
            )
        cred_path.write_text("\n".join(cred_lines) + "\n", encoding="utf-8")
        return {"snp": str(snp_path), "cred": str(cred_path)}

    def to_gentropy_parquet(
        self,
        path: str | os.PathLike[str],
        *,
        study_id: str = "APSIDAL_STUDY",
        locus_id: str | None = None,
        se: np.ndarray | None = None,
    ) -> str:
        """Write Open Targets `gentropy` StudyLocus schema Parquet. Without pyarrow, the same records go to a .jsonl file, with a warning.

        beta is per allele if the standard errors are known (se, or those that finemap() was given), otherwise on the z-score scale.
        """
        per_allele = self._per_allele(se)
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        vids = self._variant_id_list()
        p = len(self.pip)
        records: list[dict[str, Any]] = []
        for l_idx, cs in enumerate(self.credible_sets, start=1):
            ixs = [int(x) for x in cs.get("indices", cs.get("variants", []))]
            lead_j = int(cs.get("lead", ixs[0] if ixs else 0))
            lead_id = vids[lead_j] if 0 <= lead_j < p else f"var_{lead_j}"
            sl_id = f"{study_id}_{locus_id or lead_id}_cs{l_idx}"
            locus_rows = []
            for j in ixs:
                if 0 <= j < p:
                    pp_j = float(self.alpha[l_idx - 1, j]) if (l_idx - 1 < self.alpha.shape[0]) else float(self.pip[j])
                    lbf_j = float(self.lbf_variable[l_idx - 1, j]) if (l_idx - 1 < self.lbf_variable.shape[0]) else 0.0
                    b_j = float(self.mu[l_idx - 1, j]) if (l_idx - 1 < self.mu.shape[0]) else float(self.beta_mean[j])
                    b_j *= float(per_allele[j])
                    locus_rows.append({
                        "variantId": vids[j],
                        "posteriorProbability": pp_j,
                        "logBF": lbf_j,
                        "beta": b_j if math.isfinite(b_j) else None,
                    })
            records.append({
                "studyLocusId": sl_id,
                "studyId": study_id,
                "variantId": lead_id,
                "finemappingMethod": str(self.diagnostics.get("engine", "apsidal")),
                "credibleSetIndex": int(l_idx),
                "credibleSetlog10BF": float(cs.get("cs_log10bf", float(self.lbf[l_idx - 1]) / math.log(10.0) if l_idx - 1 < len(self.lbf) else 0.0)),
                "purityMinR2": float(cs.get("min_abs_corr", cs.get("purity", 1.0))) ** 2,
                "purityMeanR2": float(cs.get("mean_abs_corr", cs.get("purity", 1.0))) ** 2,
                "confidence": float(cs.get("coverage", 0.95)),
                "locus": locus_rows,
            })

        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
            if records:
                tbl = pa.Table.from_pylist(records)
            else:
                tbl = pa.table({
                    "studyLocusId": pa.array([], type=pa.string()),
                    "studyId": pa.array([], type=pa.string()),
                    "variantId": pa.array([], type=pa.string()),
                    "finemappingMethod": pa.array([], type=pa.string()),
                    "credibleSetIndex": pa.array([], type=pa.int64()),
                    "credibleSetlog10BF": pa.array([], type=pa.float64()),
                    "purityMinR2": pa.array([], type=pa.float64()),
                    "purityMeanR2": pa.array([], type=pa.float64()),
                    "confidence": pa.array([], type=pa.float64()),
                    "locus": pa.array([], type=pa.list_(pa.struct([
                        ("variantId", pa.string()), ("posteriorProbability", pa.float64()),
                        ("logBF", pa.float64()), ("beta", pa.float64()),
                    ]))),
                })
            pq.write_table(tbl, str(out_p))
            return str(out_p)
        except ImportError:
            fb_p = out_p.with_suffix(".jsonl")
            warnings.warn(f"pyarrow is not installed: wrote {fb_p} instead of a Parquet file (pip install \"apsidal[parquet]\")", UserWarning, stacklevel=2)
            fb_p.write_text("\n".join(json.dumps(r) for r in records) + ("\n" if records else ""), encoding="utf-8")
            return str(fb_p)


@dataclass
class ColocResult:
    """Output container for pairwise empirical-Bayes colocalization."""

    pp_h0: float
    pp_h1: float
    pp_h2: float
    pp_h3: float
    pp_h4: float
    snp_pp_h4: np.ndarray
    rho_overlap: float
    priors: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    variant_ids: list[str] | None = None
    signal_pairs: list[dict[str, Any]] = field(default_factory=list)
