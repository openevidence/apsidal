"""Calibrated probabilistic variant-to-gene (V2G) linking."""
from __future__ import annotations

import datetime
import math
from typing import TYPE_CHECKING, Any

import numpy as np


class _Pandas:
    """pandas, loaded at its first use: only link_genes() needs it, and it takes 40 MB and a third of a second."""

    def __getattr__(self, name: str) -> Any:
        import pandas

        return getattr(pandas, name)


if TYPE_CHECKING:
    import pandas as pd
else:
    pd = _Pandas()

_NON_REAL_NO_BOOL = (
    complex, np.complexfloating,
    datetime.date, datetime.timedelta, np.datetime64, np.timedelta64,
)
_NON_REAL_SCALARS = (bool, np.bool_) + _NON_REAL_NO_BOOL
_CHUNK_ROWS = 4096


def _first_col(df: pd.DataFrame, name: str) -> pd.Series | None:
    if name not in df.columns:
        return None
    col = df[name]
    return col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col


def _chunk_to_numpy(col: pd.Series, s0: int, s1: int, whole: bool) -> np.ndarray:
    """Slice a Series chunk to a NumPy array without lossy NA float upcasting on extension dtypes."""
    sub = col if whole else col.iloc[s0:s1]
    if isinstance(col.dtype, (np.dtype, pd.StringDtype)):
        return sub.to_numpy(copy=False)
    return sub.astype(object).to_numpy()


def _reject_non_real_dtype(dt: Any, label: str, *, allow_bool: bool = False) -> None:
    kind = getattr(dt, "kind", None)
    if (
        (not allow_bool and (kind == "b" or pd.api.types.is_bool_dtype(dt)))
        or kind in ("c", "M", "m")
        or pd.api.types.is_complex_dtype(dt)
        or pd.api.types.is_datetime64_any_dtype(dt)
        or pd.api.types.is_timedelta64_dtype(dt)
    ):
        raise TypeError(f"Unsupported non-numeric {label} dtype: {dt}")


def _coerce_real_scalar(
    v: Any,
    label: str,
    *,
    allow_bool: bool = False,
    allow_empty_str: bool = False,
) -> float:
    t = type(v)
    if t is float:
        return v
    if t is int:
        return float(v)
    if v is None or v is pd.NA or v is pd.NaT:
        return math.nan
    if t is str:
        if allow_empty_str and v == "":
            return math.nan
        return float(v)
    if t is bool:
        if not allow_bool:
            raise TypeError(f"Unsupported non-numeric {label} value: bool")
        return 1.0 if v else 0.0
    if isinstance(v, (complex, np.complexfloating)):
        raise TypeError(f"Unsupported non-numeric {label} value: {t.__name__}")
    if np.isscalar(v) and pd.isna(v):
        return math.nan
    if isinstance(v, _NON_REAL_NO_BOOL if allow_bool else _NON_REAL_SCALARS):
        raise TypeError(f"Unsupported non-numeric {label} value: {t.__name__}")
    if allow_empty_str and isinstance(v, str) and v == "":
        return math.nan
    return float(v)


def _iter_object_floats(vals: Any, label: str, allow_bool: bool):
    for v in vals:
        t = type(v)
        if t is float:
            yield v
        elif t is int:
            yield float(v)
        elif v is None or v is pd.NA or v is pd.NaT:
            yield math.nan
        elif t is str:
            yield float(v)
        elif t is bool:
            if not allow_bool:
                raise TypeError(f"Unsupported non-numeric {label} value: bool")
            yield 1.0 if v else 0.0
        else:
            yield _coerce_real_scalar(v, label, allow_bool=allow_bool)


def _iter_matched_gene_scores(
    g_ser: pd.Series,
    v_ser: pd.Series,
    name_to_idx: dict[str, int],
    label: str,
    *,
    allow_bool: bool = False,
    allow_empty_str: bool = False,
):
    """Yield (gene_idx, finite_score) for locus-matched rows in bounded chunks."""
    dt = v_ser.dtype
    mode = "obj"
    cat_vals: np.ndarray | None = None
    if isinstance(dt, np.dtype):
        k = dt.kind
        if k in ("f", "i", "u") or (allow_bool and k == "b"):
            mode = "np_real"
        elif k in ("b", "c", "M", "m"):
            raise TypeError(f"Unsupported non-numeric {label} dtype: {dt}")
    elif isinstance(dt, pd.CategoricalDtype):
        _reject_non_real_dtype(dt.categories.dtype, label, allow_bool=allow_bool)
        cat_vals = dt.categories.astype(object).to_numpy()
        mode = "cat"
    else:
        _reject_non_real_dtype(dt, label, allow_bool=allow_bool)
        if (
            pd.api.types.is_float_dtype(dt)
            or pd.api.types.is_integer_dtype(dt)
            or (allow_bool and pd.api.types.is_bool_dtype(dt))
        ):
            mode = "ext_real"

    n = len(v_ser)
    if isinstance(g_ser.dtype, pd.CategoricalDtype):
        g_ser = g_ser.astype(object)
    g_dt = g_ser.dtype
    g_fast_np = g_ser.to_numpy(copy=False) if isinstance(g_dt, np.dtype) else None
    g_is_str_ext = isinstance(g_dt, pd.StringDtype)
    g_str_direct = (
        g_is_str_ext
        or (isinstance(g_dt, np.dtype) and g_dt.kind == "U")
    ) and ("nan" not in name_to_idx and "<NA>" not in name_to_idx and "None" not in name_to_idx)
    v_fast_np = v_ser.to_numpy(dtype=np.float64, copy=False) if mode == "np_real" else None
    _get = name_to_idx.get
    _isfinite = math.isfinite

    for s0 in range(0, n, _CHUNK_ROWS):
        s1 = min(n, s0 + _CHUNK_ROWS)
        whole = (s0 == 0 and s1 == n)
        if g_fast_np is not None:
            g_list = g_fast_np[s0:s1].tolist()
        elif g_is_str_ext:
            g_list = (g_ser if whole else g_ser.iloc[s0:s1]).tolist()
        else:
            g_list = _chunk_to_numpy(g_ser, s0, s1, whole).tolist()
        if mode == "np_real":
            assert v_fast_np is not None
            v_list = v_fast_np[s0:s1].tolist()
            if g_str_direct:
                for gn, val_f in zip(g_list, v_list):
                    gi = _get(gn)
                    if gi is not None and _isfinite(val_f):
                        yield gi, val_f
            else:
                for gn, val_f in zip(g_list, v_list):
                    gi = _get(gn if type(gn) is str else str(gn))
                    if gi is not None and _isfinite(val_f):
                        yield gi, val_f
        elif mode == "ext_real":
            vc = v_ser if whole else v_ser.iloc[s0:s1]
            v_list = vc.to_numpy(dtype=np.float64, na_value=np.nan).tolist()
            for gn, val_f in zip(g_list, v_list):
                gi = _get(gn if type(gn) is str else str(gn))
                if gi is not None and _isfinite(val_f):
                    yield gi, val_f
        elif mode == "cat":
            assert cat_vals is not None
            vc = v_ser if whole else v_ser.iloc[s0:s1]
            for gn, c in zip(g_list, vc.cat.codes.to_numpy(copy=False).tolist()):
                gi = _get(gn if type(gn) is str else str(gn))
                if gi is None or c < 0:
                    continue
                val_f = _coerce_real_scalar(
                    cat_vals[c], label, allow_bool=allow_bool, allow_empty_str=allow_empty_str,
                )
                if _isfinite(val_f):
                    yield gi, val_f
        else:
            v_list = _chunk_to_numpy(v_ser, s0, s1, whole).tolist()
            for gn, raw_v in zip(g_list, v_list):
                gi = _get(gn if type(gn) is str else str(gn))
                if gi is None:
                    continue
                val_f = _coerce_real_scalar(
                    raw_v, label, allow_bool=allow_bool, allow_empty_str=allow_empty_str,
                )
                if _isfinite(val_f):
                    yield gi, val_f


def _numeric_array_f64(arr: Any, label: str, *, allow_bool: bool = False) -> np.ndarray:
    """Convert an array-like to plain float64 ndarray while rejecting non-real inputs."""
    raw = arr if type(arr) is np.ndarray else np.asarray(arr)
    dt = raw.dtype
    if dt == np.float64:
        return raw
    k = dt.kind
    if k in ("f", "i", "u") or (allow_bool and k == "b"):
        return np.asarray(raw, dtype=np.float64)
    if k in ("b", "c", "M", "m"):
        raise TypeError(f"Unsupported non-numeric {label} dtype: {dt}")
    if dt == object:
        out = np.fromiter(
            _iter_object_floats(raw.ravel(), label, allow_bool),
            dtype=np.float64,
            count=raw.size,
        )
        return out.reshape(raw.shape)
    return np.asarray(raw, dtype=np.float64)

def _strip_gene_version(gid: str) -> str:
    return str(gid).split(".")[0]


def _norm_chrom(chrom: Any) -> str:
    s = str(chrom).strip()
    if s[:3].lower() == "chr":
        s = s[3:]
    return s.upper()


def link_genes(
    finemap_result: Any,
    variant_pos: np.ndarray,
    genes: Any,
    chrom: int | str | None = None,
    eqtl_coloc: list[dict[str, Any]] | None = None,
    intaglio_links: Any = None,
    nomos_grn: Any = None,
    isocline_de: Any = None,
    is_coding: np.ndarray | None = None,
    is_exon: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute calibrated locus- and CS-level gene causal posteriors combining functional evidence."""
    pos = np.asarray(variant_pos, dtype=np.float64)
    p = pos.shape[0]
    pip_raw = np.asarray(finemap_result.pip, dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        raise ValueError("variant_pos contains non-finite values")
    if pip_raw.shape != (p,):
        raise ValueError(f"variant_pos length {p} != pip length {pip_raw.shape[0]}")
    if not np.all(np.isfinite(pip_raw)):
        raise ValueError("finemap_result.pip contains non-finite values")
    pip = np.clip(pip_raw, 0.0, 1.0)

    if isinstance(genes, pd.DataFrame):
        gdf = genes.reset_index(drop=True)
    else:
        gdf = pd.DataFrame(genes)
    G = len(gdf)
    if G == 0:
        return {"gene_scores": [], "cs_attributions": [], "diagnostics": {"n_genes": 0, "n_cs": 0}}

    g_ids = [str(x) for x in gdf["gene_id"].tolist()]
    g_names = [str(x) for x in gdf["gene_name"].tolist()] if "gene_name" in gdf.columns else g_ids
    g_tss = np.asarray(gdf["tss"].to_numpy(dtype=np.float64))
    g_start_raw = np.asarray(gdf["start"].to_numpy(dtype=np.float64)) if "start" in gdf.columns else g_tss
    g_end_raw = np.asarray(gdf["end"].to_numpy(dtype=np.float64)) if "end" in gdf.columns else g_tss
    if not (np.all(np.isfinite(g_tss)) and np.all(np.isfinite(g_start_raw)) and np.all(np.isfinite(g_end_raw))):
        raise ValueError("genes coordinates (tss/start/end) contain non-finite values")
    g_lo = np.minimum(g_start_raw, g_end_raw)
    g_hi = np.maximum(g_start_raw, g_end_raw)
    g_len = g_hi - g_lo

    id_to_idx = {_strip_gene_version(gid): i for i, gid in enumerate(g_ids)}
    name_to_idx = {gn: i for i, gn in enumerate(g_names)}

    coding_arr = np.asarray(is_coding, dtype=bool) if is_coding is not None else np.zeros(p, dtype=bool)
    exon_arr = np.asarray(is_exon, dtype=bool) if is_exon is not None else np.zeros(p, dtype=bool)
    if coding_arr.shape != (p,):
        raise ValueError(f"is_coding shape {coding_arr.shape} != ({p},)")
    if exon_arr.shape != (p,):
        raise ValueError(f"is_exon shape {exon_arr.shape} != ({p},)")

    # Variant-level evidence log-odds matrix E[g, j]
    # 1. Two-mechanism 3D Gaussian-polymer Noisy-OR contact model (exponent 2 * decay = 1.5,
    #    chromatin contact scale d0 = 10 kb): w_tss + w_body - w_tss * w_body combining
    #    promoter (TSS) contact with log-length-normalized gene-body contact 1 / (1 + 0.5 * log1p(L_g / d0)).
    #    Falls back seamlessly to pure TSS contact when start/end are absent (L_g = 0),
    #    and is continuous across all gene boundaries.
    d0 = 10_000.0
    decay = 0.75
    poly_exp = 2.0 * decay
    len_norm = (1.0 + 0.5 * np.log1p(g_len / d0))[:, None]

    def _polymer_log_dist(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt = np.abs(coords[None, :] - g_tss[:, None])
        db = np.maximum(0.0, np.maximum(g_lo[:, None] - coords[None, :], coords[None, :] - g_hi[:, None]))
        w_tss = (1.0 + dt / d0) ** (-poly_exp)
        w_body = ((1.0 + db / d0) ** (-poly_exp)) / len_norm
        w_contact = w_tss + w_body - w_tss * w_body
        return np.log(np.maximum(w_contact, 1e-300)), dt, db

    log_dist, d_tss, d_body = _polymer_log_dist(pos)
    in_body = d_body == 0.0

    # 2. Coding and exonic variant-in-gene-body evidence (empirical biological priors)
    log_coding = np.where(in_body & coding_arr[None, :], 3.5, 0.0)
    log_exon = np.where(in_body & exon_arr[None, :] & (~coding_arr[None, :]), 1.2, 0.0)

    # Extract credible sets up front for CS-level eQTL colocalization and attribution
    css = list(getattr(finemap_result, "credible_sets", []) or [])
    cs_idx_list = [np.asarray(cs["indices"], dtype=np.int64) for cs in css]
    nonempty_cs_idx = [idx for idx in cs_idx_list if idx.size > 0]

    # 3. eQTL colocalization evidence (exact CS-level P(H4 on CS_c) = sum_{k in CS_c} pp_h4 * snp_pp_h4[k],
    #    falling back to gene-level pp_h4 when snp_pp_h4 is absent or no CS is called; no double-counting)
    eqtl_gene_pp = np.zeros(G, dtype=np.float64)
    eqtl_var_pp = np.zeros((G, p), dtype=np.float64)
    if eqtl_coloc:
        for item in eqtl_coloc:
            gid = _strip_gene_version(item.get("gene_id", ""))
            gi = id_to_idx.get(gid)
            if gi is None and "gene_name" in item:
                gi = name_to_idx.get(str(item["gene_name"]))
            if gi is None:
                continue
            pp4_raw = item.get("pp_h4", 0.0)
            t = type(pp4_raw)
            if t is float:
                pp4_f = pp4_raw
            elif t is int:
                pp4_f = float(pp4_raw)
            else:
                pp4_f = _coerce_real_scalar(pp4_raw, "eqtl_coloc pp_h4")
            if not math.isfinite(pp4_f):
                continue
            pp4 = 0.0 if pp4_f <= 0.0 else (1.0 if pp4_f >= 1.0 else pp4_f)
            if pp4 > eqtl_gene_pp[gi]:
                eqtl_gene_pp[gi] = pp4
            sp = item.get("snp_pp_h4")
            used_snp = False
            if sp is not None:
                sp_raw = sp if (type(sp) is np.ndarray and sp.dtype == np.float64) else _numeric_array_f64(sp, "eqtl_coloc snp_pp_h4")
                if sp_raw.shape == (p,):
                    sp_arr = np.where(np.isfinite(sp_raw), np.clip(sp_raw, 0.0, 1.0), 0.0)
                    var_pp = pp4 * sp_arr
                    if nonempty_cs_idx:
                        eqtl_var_pp[gi] = np.maximum(eqtl_var_pp[gi], var_pp)
                        for idx in nonempty_cs_idx:
                            cs_pp = min(pp4, math.fsum(var_pp[idx].tolist()))
                            eqtl_var_pp[gi, idx] = np.maximum(eqtl_var_pp[gi, idx], cs_pp)
                        used_snp = True
            if not used_snp and pp4 > 0.0:
                eqtl_var_pp[gi] = np.maximum(eqtl_var_pp[gi], pp4)

    # 4. Chromatin accessibility-to-gene links (INTAGLIO format) with Empirical-Bayes
    #    precision-weighted fusion: specificity-normalized link strength P_tilde in [0, 1)
    #    weighted by (a) exact zero-RNG table-level cis-concordance Bayes factor v_cis
    #    (replicate-invariant deduplicated two-sided Normal(0, 1) prior) and (b) unified PIP-vs-background Bernoulli deviance
    #    enrichment (null-centered Beta(mu_bar, 1 - mu_bar) prior with locus spatial coverage
    #    floor, smooth across all p >= 1), yielding bounded log BF = log1p(kappa * P_tilde).
    log_intaglio = np.zeros((G, p), dtype=np.float64)
    p_chr = np.zeros((G, p), dtype=np.float64)
    chromatin_kappa = 0.0
    chromatin_v_cis = 0.0
    chromatin_v_var = 0.0
    if intaglio_links is not None and len(intaglio_links) > 0:
        idf = intaglio_links if isinstance(intaglio_links, pd.DataFrame) else pd.DataFrame(intaglio_links)
        chrom_str = None if chrom is None else _norm_chrom(chrom)
        chrom_match: dict[Any, bool] = {}
        ch_col = _first_col(idf, "chrom") if chrom_str is not None else None
        gn_col = _first_col(idf, "gene_name")
        gid_col = _first_col(idf, "gene_id")
        if ch_col is not None and isinstance(ch_col.dtype, pd.CategoricalDtype):
            ch_col = ch_col.astype(object)
        if gn_col is not None and isinstance(gn_col.dtype, pd.CategoricalDtype):
            gn_col = gn_col.astype(object)
        if gid_col is not None and isinstance(gid_col.dtype, pd.CategoricalDtype):
            gid_col = gid_col.astype(object)
        st_col = _first_col(idf, "start")
        en_col = _first_col(idf, "end")
        pl_col = _first_col(idf, "p_link")
        check_int_types = any(
            col is not None and not (isinstance(col.dtype, np.dtype) and col.dtype.kind in ("f", "i", "u"))
            for col in (st_col, en_col, pl_col)
        )
        if check_int_types:
            for cname, col in (("start", st_col), ("end", en_col), ("p_link", pl_col)):
                if col is not None:
                    _reject_non_real_dtype(col.dtype, f"intaglio_links {cname}")
        locus_gis: list[int] = []
        locus_pls: list[float] = []
        locus_intervals: list[tuple[float, float, float]] = []
        n_rows = len(idf)
        for s0 in range(0, n_rows, _CHUNK_ROWS):
            s1 = min(n_rows, s0 + _CHUNK_ROWS)
            whole = (s0 == 0 and s1 == n_rows)
            ch_arr = _chunk_to_numpy(ch_col, s0, s1, whole) if ch_col is not None else None
            gn_arr = _chunk_to_numpy(gn_col, s0, s1, whole) if gn_col is not None else None
            gid_arr = _chunk_to_numpy(gid_col, s0, s1, whole) if gid_col is not None else None
            st_arr = _chunk_to_numpy(st_col, s0, s1, whole) if st_col is not None else None
            en_arr = _chunk_to_numpy(en_col, s0, s1, whole) if en_col is not None else None
            pl_arr = _chunk_to_numpy(pl_col, s0, s1, whole) if pl_col is not None else None
            for i in range(s1 - s0):
                if ch_arr is not None:
                    raw_c = ch_arr[i]
                    key = raw_c if type(raw_c) is str else str(raw_c)
                    matched = chrom_match.get(key)
                    if matched is None:
                        matched = _norm_chrom(key) == chrom_str
                        chrom_match[key] = matched
                    if not matched:
                        continue
                gn_raw = "" if gn_arr is None else gn_arr[i]
                gi = name_to_idx.get(gn_raw if type(gn_raw) is str else str(gn_raw))
                if gi is None and gid_arr is not None:
                    gi = id_to_idx.get(_strip_gene_version(str(gid_arr[i])))
                if gi is None:
                    continue
                st_raw = -1.0 if st_arr is None else st_arr[i]
                en_raw = -1.0 if en_arr is None else en_arr[i]
                pl_raw = 0.0 if pl_arr is None else pl_arr[i]
                if check_int_types:
                    st = _coerce_real_scalar(st_raw, "intaglio_links start")
                    en = _coerce_real_scalar(en_raw, "intaglio_links end")
                    pl_f = _coerce_real_scalar(pl_raw, "intaglio_links p_link")
                else:
                    st = float(st_raw)
                    en = float(en_raw)
                    pl_f = float(pl_raw)
                if not (math.isfinite(st) and math.isfinite(en) and math.isfinite(pl_f)) or pl_f <= 0.0:
                    continue
                pl = 0.999999 if pl_f > 0.999999 else pl_f
                lo_p = st if st <= en else en
                hi_p = en if st <= en else st
                locus_gis.append(gi)
                locus_pls.append(pl)
                locus_intervals.append((lo_p, max(hi_p, lo_p + 1.0), pl))
                if p > 0:
                    hit = (pos >= lo_p) & (pos <= hi_p)
                    if np.any(hit):
                        p_chr[gi, hit] = np.maximum(p_chr[gi, hit], pl)

        if locus_pls and p > 0 and np.any(p_chr > 0.0):
            # 4a. Per-variant gene-specificity normalized chromatin evidence in [0, 1)
            s_j = np.sum(np.sort(p_chr, axis=0), axis=0, keepdims=True)
            p_tilde = p_chr / (1.0 - p_chr + s_j)

            # 4b. Exact zero-RNG replicate-invariant two-sided cis-structure Bayes factor (Normal(0, 1) prior)
            uniq_cis: dict[tuple[int, float, float], float] = {}
            for gi_u, (lo_u, hi_u, pl_u) in zip(locus_gis, locus_intervals):
                k_u = (gi_u, lo_u, hi_u)
                prev_u = uniq_cis.get(k_u)
                if prev_u is None or pl_u > prev_u:
                    uniq_cis[k_u] = pl_u
            u_items = sorted(uniq_cis.items())
            u_gis = [k[0] for k, _ in u_items]
            u_mids = [0.5 * (k[1] + k[2]) for k, _ in u_items]
            u_pls = [v for _, v in u_items]
            n_loc = len(u_pls)
            if G >= 2:
                num_terms: list[float] = []
                den2_terms: list[float] = []
                for c0 in range(0, n_loc, _CHUNK_ROWS):
                    c1 = min(n_loc, c0 + _CHUNK_ROWS)
                    mids_c = np.asarray(u_mids[c0:c1], dtype=np.float64)
                    pls_c = np.asarray(u_pls[c0:c1], dtype=np.float64)
                    gis_c = np.asarray(u_gis[c0:c1], dtype=np.int64)
                    ld_c, _, _ = _polymer_log_dist(mids_c)
                    mean_c = np.mean(np.sort(ld_c, axis=0), axis=0)
                    var_c = np.mean(np.sort((ld_c - mean_c[None, :]) ** 2, axis=0), axis=0)
                    z_c = ld_c[gis_c, np.arange(c1 - c0)] - mean_c
                    num_terms.extend((pls_c * z_c).tolist())
                    den2_terms.extend(((pls_c ** 2) * var_c).tolist())
                num_cis = math.fsum(sorted(num_terms))
                den2_cis = math.fsum(sorted(den2_terms))
                sum_p = math.fsum(sorted(u_pls))
                sum_p2 = math.fsum(sorted(x * x for x in u_pls))
                n_eff = (sum_p * sum_p) / max(sum_p2, 1e-12)
                if den2_cis > 1e-12:
                    z_cis = num_cis / math.sqrt(den2_cis)
                    arg_exp = min(500.0, 0.5 * n_eff * z_cis * z_cis / (1.0 + n_eff))
                    bf_cis = (1.0 / math.sqrt(1.0 + n_eff)) * math.exp(arg_exp)
                    chromatin_v_cis = bf_cis / (1.0 + bf_cis)
                else:
                    chromatin_v_cis = 0.5
            else:
                chromatin_v_cis = 0.5

            # 4c. Unified PIP-vs-background enrichment (smooth across p = 1 and p > 1)
            c_j = np.max(p_chr, axis=0)
            n1 = math.fsum(sorted(pip.tolist()))
            n0 = math.fsum(sorted((1.0 - pip).tolist()))
            s1 = math.fsum(sorted((pip * c_j).tolist()))
            s0 = math.fsum(sorted(((1.0 - pip) * c_j).tolist()))
            span = max(float(max(pos.max(), g_hi.max()) - min(pos.min(), g_lo.min())), 2.0 * d0)
            # Exact 1D genomic interval-union integral: int max_{row r covering x} p_link(r) dx / span
            import heapq
            events: list[tuple[float, int, float]] = []
            for lo_i, hi_i, pl_i in locus_intervals:
                events.append((lo_i, 0, pl_i))
                events.append((hi_i, 1, pl_i))
            events.sort(key=lambda t: (t[0], t[1]))
            active_h: list[float] = []
            removed_h: list[float] = []
            union_int = 0.0
            prev_x = events[0][0]
            ev_i = 0
            n_ev = len(events)
            while ev_i < n_ev:
                cur_x = events[ev_i][0]
                if cur_x > prev_x:
                    while active_h and removed_h and active_h[0] == removed_h[0]:
                        heapq.heappop(active_h)
                        heapq.heappop(removed_h)
                    if active_h:
                        union_int += (-active_h[0]) * (cur_x - prev_x)
                while ev_i < n_ev and events[ev_i][0] == cur_x:
                    _, etype, pl_e = events[ev_i]
                    if etype == 0:
                        heapq.heappush(active_h, -pl_e)
                    else:
                        heapq.heappush(removed_h, -pl_e)
                    ev_i += 1
                prev_x = cur_x
            cov_sp = min(0.95, max(1e-4, union_int / span))
            m_sp = max(1.0, span / d0)
            n_bg = max(n0, m_sp)
            s_bg = max(s0, n_bg * cov_sp)
            if n1 > 1e-12:
                mu_bar = (s1 + s_bg) / (n1 + n_bg)
                mu_bar_c = min(max(mu_bar, 1e-9), 1.0 - 1e-9)
                mu1 = (s1 + mu_bar) / (n1 + 1.0)
                mu0 = (s_bg + mu_bar) / (n_bg + 1.0)
                mu1_c = min(max(mu1, 1e-9), 1.0 - 1e-9)
                mu0_c = min(max(mu0, 1e-9), 1.0 - 1e-9)
                if mu1 > mu0:
                    llr = max(0.0, (
                        s1 * math.log(mu1_c / mu_bar_c)
                        + max(0.0, n1 - s1) * math.log((1.0 - mu1_c) / (1.0 - mu_bar_c))
                        + s_bg * math.log(mu0_c / mu_bar_c)
                        + max(0.0, n_bg - s_bg) * math.log((1.0 - mu0_c) / (1.0 - mu_bar_c))
                    ))
                    n_harm = (n1 * n_bg) / (n1 + n_bg)
                    log_bf = llr - 0.5 * math.log1p(n_harm)
                    chromatin_v_var = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, log_bf))))
                    chromatin_kappa = chromatin_v_cis * chromatin_v_var * math.log1p(llr)
            log_intaglio = np.log1p(chromatin_kappa * p_tilde)

    # 5. Gene-level regulatory network centrality (nomos GRNResult or DataFrame)
    log_grn = np.zeros(G, dtype=np.float64)
    if nomos_grn is not None:
        if hasattr(nomos_grn, "gene_names") and hasattr(nomos_grn, "weights"):
            raw_w = nomos_grn.weights
            w_f64 = raw_w if (type(raw_w) is np.ndarray and raw_w.dtype == np.float64) else _numeric_array_f64(raw_w, "GRN weights", allow_bool=True)
            wmat = np.abs(w_f64)
            if wmat.ndim == 2 and wmat.shape[0] > 0:
                g_strength = np.max(wmat, axis=0)
                if not np.isfinite(g_strength).all():
                    for j in np.flatnonzero(~np.isfinite(g_strength)):
                        col = wmat[:, j]
                        fin = np.isfinite(col)
                        g_strength[j] = float(np.max(col[fin])) if np.any(fin) else 0.0
            else:
                g_strength = np.zeros(0, dtype=np.float64)
            for gn, val in zip(nomos_grn.gene_names, g_strength.tolist()):
                gi = name_to_idx.get(gn if type(gn) is str else str(gn))
                if gi is not None and val > 0.0:
                    v = math.log1p(val if val < 1.0 else 1.0)
                    if v > log_grn[gi]:
                        log_grn[gi] = v
        elif isinstance(nomos_grn, pd.DataFrame) and len(nomos_grn) > 0:
            gcol = "target" if "target" in nomos_grn.columns else ("gene_name" if "gene_name" in nomos_grn.columns else None)
            wcol = "weight" if "weight" in nomos_grn.columns else None
            if gcol and wcol:
                g_ser = _first_col(nomos_grn, gcol)
                w_ser = _first_col(nomos_grn, wcol)
                max_w = [0.0] * G
                for gi, val_f in _iter_matched_gene_scores(
                    g_ser, w_ser, name_to_idx, "GRN weight", allow_bool=True, allow_empty_str=True,
                ):
                    av = -val_f if val_f < 0.0 else val_f
                    if av > max_w[gi]:
                        max_w[gi] = av
                for gi, av in enumerate(max_w):
                    if av > 0.0:
                        log_grn[gi] = math.log1p(av if av < 1.0 else 1.0)

    # 6. Differential expression / lfsr support (Isocline IsoclineResult or DataFrame)
    log_de = np.zeros(G, dtype=np.float64)
    if isocline_de is not None:
        tdf = isocline_de.table if hasattr(isocline_de, "table") else isocline_de
        if isinstance(tdf, pd.DataFrame) and len(tdf) > 0:
            gcol = "gene" if "gene" in tdf.columns else ("gene_name" if "gene_name" in tdf.columns else None)
            scol = "lfsr" if "lfsr" in tdf.columns else ("padj" if "padj" in tdf.columns else None)
            if gcol and scol:
                g_ser = _first_col(tdf, gcol)
                s_ser = _first_col(tdf, scol)
                for gi, val_f in _iter_matched_gene_scores(g_ser, s_ser, name_to_idx, f"DE {scol}"):
                    prob_de = 0.0 if val_f >= 1.0 else (1.0 if val_f <= 0.0 else 1.0 - val_f)
                    v = math.log1p(prob_de)
                    if v > log_de[gi]:
                        log_de[gi] = v

    # Combine per-variant gene posterior P(g | variant j is causal)
    # Zero-tuning eQTL colocalization log(1 + odds) = -log(1 - q_eqtl)
    log_eqtl_var = -np.log1p(-np.clip(eqtl_var_pp, 0.0, 0.999999))  # upper clip avoids -log(0) at p=1
    logits_gj = (
        log_dist
        + log_coding
        + log_exon
        + log_intaglio
        + log_eqtl_var
        + log_grn[:, None]
        + log_de[:, None]
    )
    # Include scale-invariant (IIA-preserving) unmapped/non-regulatory background
    # state g = 0 using tempered peak cis-contact weight 0.10 * max_g(w_dist)^decay
    # (independent of candidate gene count G so sparse loci are not crushed while gene
    # deserts are damped and sum_g P(g | j) < 1), anchored by the prior-weighted mean
    # chromatin log-BF to preserve cross-locus posterior calibration.
    if p > 0:
        max_ld = np.max(log_dist, axis=0, keepdims=True)
        log_w0 = math.log(0.10) + decay * max_ld
        if chromatin_kappa > 0.0:
            ex0 = np.exp(log_dist - max_ld)
            q0 = ex0 / np.maximum(np.sum(np.sort(ex0, axis=0), axis=0, keepdims=True), 1e-12)
            log_w0 = log_w0 + np.sum(np.sort(q0 * log_intaglio, axis=0), axis=0, keepdims=True)
        mx = np.maximum(np.max(logits_gj, axis=0, keepdims=True), log_w0)
        ex = np.exp(logits_gj - mx)
        denom = np.sum(np.sort(ex, axis=0), axis=0, keepdims=True) + np.exp(log_w0 - mx)
        p_g_given_j = ex / np.maximum(denom, 1e-12)
    else:
        p_g_given_j = np.zeros((G, 0), dtype=np.float64)

    # Per-CS attribution
    cs_attributions: list[dict[str, Any]] = []
    alpha = np.asarray(getattr(finemap_result, "alpha", np.zeros((0, p))), dtype=np.float64)
    for cs_i, (cs, idx) in enumerate(zip(css, cs_idx_list)):
        if idx.size == 0:
            continue
        comp = int(cs.get("component", -1))
        if 0 <= comp < alpha.shape[0]:
            w_j = alpha[comp, idx]
        else:
            w_j = pip[idx]
        w_sum = math.fsum(sorted(w_j.tolist()))
        if w_sum <= 1e-12:
            w_j = np.full(len(idx), 1.0 / len(idx))
        else:
            w_j = w_j / w_sum
        p_g_cs = np.array([math.fsum(sorted((p_g_given_j[g, idx] * w_j).tolist())) for g in range(G)], dtype=np.float64)
        cs_attributions.append({
            "cs_index": int(cs_i),
            "component": comp,
            "gene_posteriors": {g_names[g]: float(p_g_cs[g]) for g in range(G)},
            "top_gene": g_names[int(np.argmax(p_g_cs))],
            "top_posterior": float(np.max(p_g_cs)),
        })

    # Locus-level gene posterior via exact law of total probability over mutually exclusive
    # variants within a credible set, normalized by max(1.0, pip_sum) when multiple signals exist.
    pip_sum = math.fsum(sorted(pip.tolist()))
    if pip_sum > 1e-12:
        post_g = np.array([math.fsum(sorted((p_g_given_j[g] * pip).tolist())) for g in range(G)], dtype=np.float64) / max(1.0, pip_sum)
        log_ev_g = np.array([math.fsum(sorted((logits_gj[g] * pip).tolist())) for g in range(G)], dtype=np.float64) / pip_sum
    else:
        post_g = np.zeros(G, dtype=np.float64)
        log_ev_g = np.zeros(G, dtype=np.float64)

    # Normalize safely to guarantee sum <= 1.0
    tot = math.fsum(post_g.tolist())
    if tot > 1.0:
        post_g = post_g / tot

    gene_scores = []
    for g in range(G):
        gene_scores.append({
            "gene_id": g_ids[g],
            "gene_name": g_names[g],
            "posterior": float(post_g[g]),
            "log_evidence": float(log_ev_g[g]),
            "min_dist_tss": float(np.min(d_tss[g])) if p > 0 else 0.0,
            "max_eqtl_pp_h4": float(eqtl_gene_pp[g]),
            "has_coding_variant": bool(np.any(in_body[g] & coding_arr)),
        })
    gene_scores.sort(key=lambda d: (-d["posterior"], d["min_dist_tss"]))

    return {
        "gene_scores": gene_scores,
        "cs_attributions": cs_attributions,
        "diagnostics": {
            "n_genes": int(G),
            "n_variants": int(p),
            "n_cs": int(len(css)),
            "pip_sum": float(pip_sum),
            "posterior_sum": float(np.sum(post_g)),
            "n_eqtl_coloc": int(len(eqtl_coloc)) if eqtl_coloc else 0,
            "chromatin_eb_kappa": float(chromatin_kappa),
            "chromatin_v_cis": float(chromatin_v_cis),
            "chromatin_v_var": float(chromatin_v_var),
        },
    }
