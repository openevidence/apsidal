"""Zero-dependency genetics I/O readers (PLINK1, LDstore2 .bcor, .ld, VCF, sumstats) & allele harmonizer."""
from __future__ import annotations

import csv
import gzip
import io
import math
import os
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _open_text(path: str | os.PathLike[str]):
    p = Path(path)
    if p.suffix.lower() in (".gz", ".bgz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return open(p, "r", encoding="utf-8", errors="replace")


def _norm_chr(c: Any) -> str:
    s = str(c).strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    return s.upper()


def _complement(allele: str) -> str | None:
    a = allele.upper()
    out = []
    for ch in a:
        if ch not in _COMPLEMENT:
            return None
        out.append(_COMPLEMENT[ch])
    return "".join(out)


def _is_palindromic(a1: str, a2: str) -> bool:
    u1, u2 = a1.upper(), a2.upper()
    return (u1 == "A" and u2 == "T") or (u1 == "T" and u2 == "A") or (u1 == "C" and u2 == "G") or (u1 == "G" and u2 == "C")


def read_plink(prefix: str | os.PathLike[str]) -> dict[str, Any]:
    """Read PLINK1 SNP-major `.bed` / `.bim` / `.fam` into float64 dosage matrix X (n_samples, n_variants) with NaN for missing."""
    pfx = Path(prefix)
    if pfx.suffix.lower() in (".bed", ".bim", ".fam"):
        pfx = pfx.with_suffix("")
    bed_p, bim_p, fam_p = pfx.with_suffix(".bed"), pfx.with_suffix(".bim"), pfx.with_suffix(".fam")
    for req in (bed_p, bim_p, fam_p):
        if not req.exists():
            raise FileNotFoundError(f"PLINK1 file not found: {req}")

    samples: list[dict[str, str]] = []
    with open(fam_p, "r", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) >= 2:
                samples.append({"fid": parts[0], "iid": parts[1]})
    n = len(samples)

    variants: list[dict[str, Any]] = []
    with open(bim_p, "r", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) >= 6:
                variants.append({
                    "chr": _norm_chr(parts[0]),
                    "rsid": parts[1],
                    "cm": float(parts[2]),
                    "pos": int(parts[3]),
                    "alt": parts[4].upper(),  # PLINK A1 (counted allele)
                    "ref": parts[5].upper(),  # PLINK A2
                    "a1": parts[4].upper(),
                    "a2": parts[5].upper(),
                })
    p = len(variants)

    raw = bed_p.read_bytes()
    if len(raw) < 3 or raw[:2] != b"\x6c\x1b":
        raise ValueError(f"Invalid PLINK1 .bed magic bytes in {bed_p}")
    mode = raw[2]
    if mode != 1:
        raise ValueError(f"Only SNP-major PLINK1 .bed files (mode=1) are supported; got mode={mode}")

    n_bytes = (n + 3) // 4
    expected = 3 + p * n_bytes
    if len(raw) != expected:
        raise ValueError(f"PLINK1 .bed size mismatch: expected {expected} bytes for n={n}, p={p}, got {len(raw)}")

    # Vectorized 2-bit unpack: 00 -> 2.0 (hom A1), 01 -> NaN (missing), 10 -> 1.0 (het), 11 -> 0.0 (hom A2)
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    arr = np.frombuffer(raw, dtype=np.uint8, offset=3).reshape(p, n_bytes)
    codes = np.empty((p, n_bytes * 4), dtype=np.uint8)
    codes[:, 0::4] = arr & 0x03
    codes[:, 1::4] = (arr >> 2) & 0x03
    codes[:, 2::4] = (arr >> 4) & 0x03
    codes[:, 3::4] = (arr >> 6) & 0x03
    X = lut[codes[:, :n]].T.copy()  # (n, p) float64
    return {
        "X": X,
        "variants": variants,
        "variant_ids": [v["rsid"] for v in variants],
        "samples": samples,
        "sample_ids": [s["iid"] for s in samples],
    }


def read_bcor(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read LDstore2 `.bcor` v1.1 binary correlation file into symmetric float64 matrix R (p, p) + variant metadata."""
    data = Path(path).read_bytes()
    if len(data) < 32 or data[:7] != b"bcor1.1":
        raise ValueError(f"Unsupported or invalid LDstore2 .bcor header in {path} (expected bcor1.1)")
    _, n_samples, n_snps, comp, corr_off = struct.unpack_from("<QIIBQ", data, 7)
    item_bytes_map = {0: 2, 1: 4, 2: 8, 3: 1}
    if comp not in item_bytes_map:
        raise ValueError(f"Unsupported .bcor compression code: {comp}")
    total_len = len(data)
    if corr_off < 32 or corr_off > total_len:
        raise ValueError(f"Truncated or corrupt .bcor correlation offset: corr_off={corr_off}, file_len={total_len}")
    # Every variant record has 24 bytes of fixed fields, so a forged n_snps is refused before anything is allocated
    if n_snps * 24 > corr_off - 32:
        raise ValueError(f"Truncated or corrupt .bcor metadata section: n_snps={n_snps} cannot fit in {corr_off - 32} bytes")
    n_pairs = (n_snps * (n_snps - 1)) // 2
    need_corr_bytes = n_pairs * item_bytes_map[comp]
    if corr_off + need_corr_bytes > total_len:
        raise ValueError(
            f"Truncated .bcor correlation block: need {need_corr_bytes} bytes at offset {corr_off}, file has {total_len}"
        )

    off = 32
    variants: list[dict[str, Any]] = []
    for vi in range(n_snps):
        if off + 10 > corr_off:
            raise ValueError(f"Truncated .bcor variant {vi} rsid length")
        (rec_len, _) = struct.unpack_from("<II", data, off); off += 8  # bytes that follow this field, index of the variant
        rec_end = off - 4 + rec_len
        (rs_len,) = struct.unpack_from("<H", data, off); off += 2
        if off + rs_len + 6 > corr_off:
            raise ValueError(f"Truncated .bcor variant {vi} rsid/pos/chr header")
        rsid = data[off : off + rs_len].decode("utf-8", errors="replace"); off += rs_len
        (pos,) = struct.unpack_from("<I", data, off); off += 4
        (ch_len,) = struct.unpack_from("<H", data, off); off += 2
        if off + ch_len + 4 > corr_off:
            raise ValueError(f"Truncated .bcor variant {vi} chrom/a1 length")
        chrom = _norm_chr(data[off : off + ch_len].decode("utf-8", errors="replace")); off += ch_len
        (a1_len,) = struct.unpack_from("<I", data, off); off += 4
        if off + a1_len + 4 > corr_off:
            raise ValueError(f"Truncated .bcor variant {vi} a1/a2 length")
        a1 = data[off : off + a1_len].decode("utf-8", errors="replace").upper(); off += a1_len
        (a2_len,) = struct.unpack_from("<I", data, off); off += 4
        if off + a2_len > corr_off:
            raise ValueError(f"Truncated .bcor variant {vi} a2 allele")
        a2 = data[off : off + a2_len].decode("utf-8", errors="replace").upper(); off += a2_len
        if off != rec_end:
            raise ValueError(f"Corrupt .bcor variant {vi}: record of {rec_len} bytes does not end where it should")
        variants.append({"chr": chrom, "pos": int(pos), "rsid": rsid, "a1": a1, "a2": a2, "alt": a1, "ref": a2})

    # r is stored as the unsigned integer (r + 1) x 2^(bits - 2); 13/16 of the range stands for a missing value
    n_b = item_bytes_map[comp]
    code = np.frombuffer(data, dtype=f"<u{n_b}", count=n_pairs, offset=corr_off)
    vals = np.where(code == np.array(13 << (8 * n_b - 4), dtype=code.dtype), np.nan, np.ldexp(code.astype(np.float64), 2 - 8 * n_b) - 1.0)

    R = np.eye(n_snps, dtype=np.float64)
    iu = np.triu_indices(n_snps, k=1)
    R[iu] = vals
    R[(iu[1], iu[0])] = vals
    return {
        "R": R,
        "variants": variants,
        "variant_ids": [v["rsid"] for v in variants],
        "n_samples": int(n_samples),
    }


def read_ld(path: str | os.PathLike[str]) -> np.ndarray:
    """Read an LD correlation matrix from `.npy`, `.npz`, `.bcor`, `.ld`, `.ld.gz`, `.tsv`, or `.csv`."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".bcor"):
        return read_bcor(p)["R"]
    if low.endswith(".npy"):
        return np.asarray(np.load(p), dtype=np.float64)
    if low.endswith(".npz"):
        with np.load(p) as z:
            name = next((k for k in ("R", "ld", "LD", "corr") if k in z), z.files[0])
            return np.asarray(z[name], dtype=np.float64)
    rows: list[list[float]] = []
    with _open_text(p) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split(",") if ("," in s and "\t" not in s and " " not in s) else s.split()
            rows.append([float(x) for x in toks])
    R = np.asarray(rows, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"LD file {path} did not form a square matrix (got shape {R.shape})")
    return R


def read_vcf(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read `.vcf` or `.vcf.gz` dosages (`DS` if present, else `GT`) into float64 X (n_samples, n_variants)."""
    samples: list[str] = []
    variants: list[dict[str, Any]] = []
    cols: list[np.ndarray] = []

    with _open_text(path) as fh:
        for ln in fh:
            if ln.startswith("##"):
                continue
            if ln.startswith("#CHROM"):
                parts = ln.rstrip("\r\n").split("\t")
                samples = parts[9:]
                continue
            s = ln.rstrip("\r\n")
            if not s:
                continue
            parts = s.split("\t")
            if len(parts) < 10:
                continue
            chrom, pos_s, vid, ref, alt, _, _, _, fmt = parts[:9]
            fmt_keys = fmt.split(":")
            ds_idx = fmt_keys.index("DS") if "DS" in fmt_keys else -1
            gt_idx = fmt_keys.index("GT") if "GT" in fmt_keys else -1
            n_s = len(parts) - 9
            vals = np.full(n_s, np.nan, dtype=np.float64)
            for i, cell in enumerate(parts[9:]):
                sub = cell.split(":")
                if ds_idx >= 0 and ds_idx < len(sub) and sub[ds_idx] not in (".", ""):
                    try:
                        vals[i] = float(sub[ds_idx])
                        continue
                    except ValueError:
                        pass
                if gt_idx >= 0 and gt_idx < len(sub):
                    gt = sub[gt_idx]
                    if "." in gt or gt == "":
                        vals[i] = np.nan
                    else:
                        sep = "|" if "|" in gt else "/"
                        alleles = gt.split(sep)
                        try:
                            vals[i] = float(sum(1 if int(a) > 0 else 0 for a in alleles))
                        except ValueError:
                            vals[i] = np.nan
            variants.append({
                "chr": _norm_chr(chrom),
                "pos": int(pos_s),
                "rsid": vid if vid != "." else f"{_norm_chr(chrom)}:{pos_s}:{ref.upper()}:{alt.upper()}",
                "ref": ref.upper(),
                "alt": alt.upper(),
            })
            cols.append(vals)

    X = np.column_stack(cols) if cols else np.zeros((len(samples), 0), dtype=np.float64)
    return {
        "X": X,
        "variants": variants,
        "variant_ids": [v["rsid"] for v in variants],
        "sample_ids": samples,
    }


_SS_ALIASES = {
    "chr": ("chr", "#chr", "chrom", "#chrom", "chromosome"),
    "pos": ("pos", "bp", "position", "base_pair_location", "pos_b38", "pos_b37"),
    "rsid": ("rsid", "snp", "id", "variant", "variant_id", "markername", "rsids"),
    "ref": ("ref", "a2", "nea", "other_allele", "allele2", "non_effect_allele", "ref_allele"),
    "alt": ("alt", "a1", "ea", "effect_allele", "allele1", "alt_allele"),
    "beta": ("beta", "b", "effect", "slope", "log_odds"),
    "se": ("se", "stderr", "sebeta", "standard_error", "beta_se"),
    "z": ("z", "zscore", "z_score", "tstat", "stat"),
    "p": ("p", "pval", "p_value", "pvalue", "p_val"),
    "n": ("n", "neff", "n_eff", "sample_size", "obs_ct"),
    "eaf": ("eaf", "af", "af_alt", "a1freq", "freq", "effect_allele_frequency"),  # not "maf": the minor allele need not be the effect allele
}


def read_sumstats(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read GWAS summary statistics TSV/CSV/whitespace (plain or `.gz`) with canonical column normalization."""
    with _open_text(path) as fh:
        lines = [ln.rstrip("\r\n") for ln in fh if ln.strip() and not ln.startswith("##")]
    if not lines:
        raise ValueError(f"Empty summary statistics file: {path}")
    hdr_ln = lines[0]
    delim = "\t" if "\t" in hdr_ln else ("," if "," in hdr_ln else None)
    headers = hdr_ln.split(delim) if delim is not None else hdr_ln.split()
    h_low = {h.strip().lower(): i for i, h in enumerate(headers)}

    col_idx: dict[str, int] = {}
    for canon, aliases in _SS_ALIASES.items():
        for al in aliases:
            if al in h_low:
                col_idx[canon] = h_low[al]
                break

    def _fparse(tok: str) -> float:
        t = tok.strip()
        if t in ("", "NA", "NaN", "nan", "."):
            return math.nan
        return float(t)

    n_rows = len(lines) - 1
    variants: list[dict[str, Any]] = []
    beta = np.full(n_rows, np.nan, dtype=np.float64)
    se = np.full(n_rows, np.nan, dtype=np.float64)
    z = np.full(n_rows, np.nan, dtype=np.float64)
    n_arr = np.full(n_rows, np.nan, dtype=np.float64)
    eaf = np.full(n_rows, np.nan, dtype=np.float64)

    for r_i, ln in enumerate(lines[1:]):
        toks = ln.split(delim) if delim is not None else ln.split()
        ch = _norm_chr(toks[col_idx["chr"]]) if "chr" in col_idx and col_idx["chr"] < len(toks) else ""
        pos = int(float(toks[col_idx["pos"]])) if "pos" in col_idx and col_idx["pos"] < len(toks) else r_i
        ref = toks[col_idx["ref"]].strip().upper() if "ref" in col_idx and col_idx["ref"] < len(toks) else ""
        alt = toks[col_idx["alt"]].strip().upper() if "alt" in col_idx and col_idx["alt"] < len(toks) else ""
        rs = toks[col_idx["rsid"]].strip() if "rsid" in col_idx and col_idx["rsid"] < len(toks) else f"{ch}:{pos}:{ref}:{alt}"
        if "beta" in col_idx and col_idx["beta"] < len(toks):
            beta[r_i] = _fparse(toks[col_idx["beta"]])
        if "se" in col_idx and col_idx["se"] < len(toks):
            se[r_i] = _fparse(toks[col_idx["se"]])
        if "z" in col_idx and col_idx["z"] < len(toks):
            z[r_i] = _fparse(toks[col_idx["z"]])
        if "n" in col_idx and col_idx["n"] < len(toks):
            n_arr[r_i] = _fparse(toks[col_idx["n"]])
        if "eaf" in col_idx and col_idx["eaf"] < len(toks):
            eaf[r_i] = _fparse(toks[col_idx["eaf"]])
        variants.append({"chr": ch, "pos": pos, "rsid": rs, "ref": ref, "alt": alt, "eaf": float(eaf[r_i])})

    # Derive z from beta/se wherever z is missing!
    need_z = ~np.isfinite(z) & np.isfinite(beta) & np.isfinite(se) & (se > 0.0)
    z = np.where(need_z, beta / np.where(need_z, se, 1.0), z)
    return {
        "variants": variants,
        "variant_ids": [v["rsid"] for v in variants],
        "beta": beta,
        "se": se,
        "z": z,
        "n": n_arr if np.any(np.isfinite(n_arr)) else None,
        "eaf": eaf if np.any(np.isfinite(eaf)) else None,
    }


def _match_allele_sign(
    ref_ss: str,
    alt_ss: str,
    ref_ld: str,
    alt_ld: str,
    eaf_ss: float | None = None,
    eaf_ld: float | None = None,
    palindromic_eaf_tol: float = 0.08,
) -> int | None:
    """Return +1 (same direction), -1 (flipped allele/strand), or None (incompatible/ambiguous)."""
    r1, a1 = ref_ss.upper(), alt_ss.upper()
    r2, a2 = ref_ld.upper(), alt_ld.upper()
    if not r1 or not a1 or not r2 or not a2:
        return 1

    if _is_palindromic(r2, a2):
        if {r1, a1} != {r2, a2}:
            return None
        # Disambiguate palindromic A/T or C/G via EAF when available and away from 0.5!
        ss_ok = eaf_ss is not None and math.isfinite(eaf_ss)
        ld_ok = eaf_ld is not None and math.isfinite(eaf_ld)
        if (ss_ok and abs(eaf_ss - 0.5) < palindromic_eaf_tol) or (ld_ok and abs(eaf_ld - 0.5) < palindromic_eaf_tol):
            return None
        if ss_ok and ld_ok:
            d_same = abs(eaf_ss - eaf_ld)
            d_flip = abs((1.0 - eaf_ss) - eaf_ld)
            return 1 if d_same <= d_flip else -1
        # No EAF: trust literal REF/ALT orientation if exact match
        return 1 if (r1 == r2 and a1 == a2) else -1

    # Non-palindromic: check exact, swapped, strand complement, and strand complement + swapped
    if r1 == r2 and a1 == a2:
        return 1
    if r1 == a2 and a1 == r2:
        return -1
    cr1, ca1 = _complement(r1), _complement(a1)
    if cr1 is not None and ca1 is not None:
        if cr1 == r2 and ca1 == a2:
            return 1
        if cr1 == a2 and ca1 == r2:
            return -1
    return None


def harmonize_sumstats_ld(
    sumstats: dict[str, Any],
    ld_variants: Sequence[dict[str, Any]],
    R: np.ndarray | None = None,
    *,
    palindromic_eaf_tol: float = 0.08,
) -> dict[str, Any]:
    """Harmonize GWAS summary statistics to an LD reference panel (REF/ALT swap, strand flip, palindromic EAF, dedup)."""
    ss_vars = sumstats["variants"]
    z_ss = np.asarray(sumstats["z"], dtype=np.float64)
    b_ss = np.asarray(sumstats["beta"], dtype=np.float64) if sumstats.get("beta") is not None else np.full(len(ss_vars), np.nan)
    se_ss = np.asarray(sumstats["se"], dtype=np.float64) if sumstats.get("se") is not None else np.full(len(ss_vars), np.nan)
    n_ss = np.asarray(sumstats["n"], dtype=np.float64) if sumstats.get("n") is not None else None
    eaf_ss = np.asarray(sumstats["eaf"], dtype=np.float64) if sumstats.get("eaf") is not None else None

    # Index sumstats rows by (chr, pos) and by rsid for O(p) lookup!
    by_cp: dict[tuple[str, int], list[int]] = {}
    by_rs: dict[str, list[int]] = {}
    for i, v in enumerate(ss_vars):
        cp = (_norm_chr(v.get("chr", "")), int(v.get("pos", -1)))
        by_cp.setdefault(cp, []).append(i)
        rs = str(v.get("rsid", ""))
        if rs:
            by_rs.setdefault(rs, []).append(i)

    kept_ld: list[int] = []
    kept_ss: list[int] = []
    signs: list[int] = []
    used_ss: set[int] = set()

    for j, lv in enumerate(ld_variants):
        cp = (_norm_chr(lv.get("chr", "")), int(lv.get("pos", -1)))
        rs = str(lv.get("rsid", ""))
        cands = list(by_cp.get(cp, ()))
        if not cands and rs:
            cands = list(by_rs.get(rs, ()))
        if not cands:
            continue
        r_ld = str(lv.get("ref", lv.get("a2", ""))).upper()
        a_ld = str(lv.get("alt", lv.get("a1", ""))).upper()
        eaf_l = lv.get("eaf")
        matched = None
        for idx_s in cands:
            if idx_s in used_ss:
                continue
            sv = ss_vars[idx_s]
            es = float(eaf_ss[idx_s]) if eaf_ss is not None else sv.get("eaf")
            sgn = _match_allele_sign(
                str(sv.get("ref", "")), str(sv.get("alt", "")),
                r_ld, a_ld, eaf_ss=es, eaf_ld=eaf_l,
                palindromic_eaf_tol=palindromic_eaf_tol,
            )
            if sgn is not None:
                matched = (idx_s, sgn)
                break
        if matched is not None:
            idx_s, sgn = matched
            used_ss.add(idx_s)
            kept_ld.append(j)
            kept_ss.append(idx_s)
            signs.append(sgn)

    ks = np.array(kept_ss, dtype=np.int64)
    kl = np.array(kept_ld, dtype=np.int64)
    sg = np.array(signs, dtype=np.int8)
    sg_f = sg.astype(np.float64)

    out_R = None if R is None else np.asarray(R, dtype=np.float64)[np.ix_(kl, kl)].copy()
    out_vars = [dict(ld_variants[int(j)]) for j in kl]
    out_eaf = None
    if eaf_ss is not None:
        e_sub = eaf_ss[ks]
        out_eaf = np.where(sg < 0, 1.0 - e_sub, e_sub)

    return {
        "z": z_ss[ks] * sg_f,
        "beta": b_ss[ks] * sg_f,
        "se": se_ss[ks].copy(),
        "n": None if n_ss is None else n_ss[ks].copy(),
        "eaf": out_eaf,
        "R": out_R,
        "variants": out_vars,
        "variant_ids": [str(v.get("rsid", f"{v.get('chr','')}:{v.get('pos','')}")) for v in out_vars],
        "signs": sg,
        "matched_ld_idx": kl,
        "matched_ss_idx": ks,
        "n_dropped": int(len(ld_variants) - len(kl)),
    }
