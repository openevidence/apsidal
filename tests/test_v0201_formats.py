"""Summary statistics as ten programs write them: from the file to fine-mapped variants with effects in the right direction and per allele."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import apsidal
from apsidal import _native
from apsidal._cli import main
from apsidal._io import _match_allele_sign

P, N, CAUSAL = 388, 1200, {60: 0.45, 190: -0.40, 320: 0.42}
FORMATS = ("plink2_linear", "plink2_logistic", "regenie", "bolt", "saige", "metal", "finngen", "gwas_catalog", "cojo", "gemma")


def _write_bed(prefix: Path, X: np.ndarray, variants: list[tuple[str, str, int, str, str]]) -> None:
    prefix.with_suffix(".fam").write_text("".join(f"f{i} i{i} 0 0 0 -9\n" for i in range(len(X))))
    prefix.with_suffix(".bim").write_text("".join(f"{c}\t{rs}\t0\t{pos}\t{a1}\t{a2}\n" for c, rs, pos, a1, a2 in variants))
    code = np.array([3, 2, 0], dtype=np.uint8)[X.astype(int)]  # copies of A1: 0, 1, 2
    code = np.vstack([code, np.zeros((-len(X) % 4, X.shape[1]), dtype=np.uint8)]).reshape(-1, 4, X.shape[1])
    raw = (code << np.array([0, 2, 4, 6], dtype=np.uint8)[None, :, None]).sum(axis=1, dtype=np.uint8)
    prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01" + raw.T.tobytes())


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """A panel, a trait with three causal variants, and the regression of the trait on every variant, per copy of the allele A1."""
    d, rng = tmp_path_factory.mktemp("formats"), np.random.default_rng(20201)
    i = np.arange(P)
    L = np.linalg.cholesky(np.where(i[:, None] // 97 == i[None, :] // 97, 0.93 ** np.abs(i[:, None] - i[None, :]), 0.0))
    freq = rng.uniform(0.25, 0.75, P)
    cut = np.array([np.quantile(rng.standard_normal(20000), f) for f in freq])
    X = sum((rng.standard_normal((N, P)) @ L.T < cut).astype(float) for _ in range(2))
    pairs = [("A", "G"), ("C", "T"), ("G", "T"), ("A", "C"), ("AT", "A"), ("C", "CAG")]
    variants = [("3", f"rs{1000 + j}", 50_000 + 137 * j, *pairs[rng.integers(len(pairs))]) for j in range(P)]
    _write_bed(d / "panel", X, variants)
    y = X[:, list(CAUSAL)] @ np.array(list(CAUSAL.values())) + rng.standard_normal(N)
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    ss = np.sum(Xc * Xc, axis=0)
    beta = Xc.T @ yc / ss
    se = np.sqrt((yc @ yc - beta * beta * ss) / (N - 2) / ss)
    return dict(d=d, variants=variants, beta=beta, se=se, freq=X.mean(axis=0) / 2, swap=rng.random(P) < 0.5)


def _rows(s: dict, kind: str) -> list[list[str]]:
    """The table that a program would write. In half of the variants the effect is that of the allele that the panel does not count."""
    f = lambda v: f"{v:.9g}"
    out: list[list[str]] = []
    for j, (c, rs, pos, a1, a2) in enumerate(s["variants"]):
        sw = bool(s["swap"][j])
        ea, oa = (a2, a1) if sw else (a1, a2)
        b, e, af = (-1 if sw else 1) * s["beta"][j], s["se"][j], (1 - s["freq"][j]) if sw else s["freq"][j]
        t, n, pv = b / e, str(N), "1e-4"
        ref, alt = (ea, oa) if j % 2 else (oa, ea)  # PLINK 2 and FinnGen know REF and ALT; in PLINK 2 the effect can be that of either
        if kind == "plink2_linear":
            out.append([c, str(pos), rs, ref, alt, "Y", ea, oa, f(af), "ADD", n, f(b), f(e), f(t), pv, "."])
            out.append([c, str(pos), rs, ref, alt, "Y", ea, oa, f(af), "SEX", n, "0.7", "0.01", "70", "1e-300", "."])
        elif kind == "plink2_logistic":
            out.append([c, str(pos), rs, ref, alt, "N", ea, "ADD", n, f(np.exp(b)), f(e), f(t), pv, "."])
        elif kind == "regenie":
            out.append([c, str(pos), rs, oa, ea, f(af), "1", n, "ADD", f(b), f(e), f(t * t), "4", "NA"])
        elif kind == "bolt":  # GENPOS: Morgans
            out.append([rs, c, str(pos), f(pos * 1e-8), ea, oa, f(af), "0", f(b), f(e), pv, pv])
        elif kind == "saige":  # the score and its variance: Tstat = BETA x var
            out.append([c, str(pos), rs, oa, ea, f(af * 2 * N), f(af), "0", f(b), f(e), f(b / e**2), f(1 / e**2), pv, n])
        elif kind == "metal":
            out.append([rs, ea.lower(), oa.lower(), f(af), "0.01", f(b), f(e), pv, "++"])
        elif kind == "finngen":
            out.append([c, str(pos), oa, ea, rs, "GENE", pv, "4", f(b), f(e), f(af), f(af), f(af)])
        elif kind == "gwas_catalog":
            out.append([c, str(pos), ea, oa, f(b), f(e), f(af), pv, rs, n])
        elif kind == "cojo":
            out.append([rs, ea, oa, f(af), f(b), f(e), pv, n])
        elif kind == "gemma":
            out.append([c, rs, str(pos), "0", ea, oa, f(af), f(b), f(e), "-1", "1", pv])
    return out


HEADERS = {
    "plink2_linear": "#CHROM POS ID REF ALT PROVISIONAL_REF? A1 OMITTED A1_FREQ TEST OBS_CT BETA SE T_STAT P ERRCODE",
    "plink2_logistic": "#CHROM POS ID REF ALT FIRTH? A1 TEST OBS_CT OR LOG(OR)_SE Z_STAT P ERRCODE",
    "regenie": "CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P EXTRA",
    "bolt": "SNP CHR BP GENPOS ALLELE1 ALLELE0 A1FREQ F_MISS BETA SE P_BOLT_LMM_INF P_BOLT_LMM",
    "saige": "CHR POS MarkerID Allele1 Allele2 AC_Allele2 AF_Allele2 MissingRate BETA SE Tstat var p.value N",
    "metal": "MarkerName Allele1 Allele2 Freq1 FreqSE Effect StdErr P-value Direction",
    "finngen": "#chrom pos ref alt rsids nearest_genes pval mlogp beta sebeta af_alt af_alt_cases af_alt_controls",
    "gwas_catalog": "chromosome base_pair_location effect_allele other_allele beta standard_error effect_allele_frequency p_value rsid n",
    "cojo": "SNP A1 A2 freq b se p N",
    "gemma": "chr rs ps n_miss allele1 allele0 af beta se logl_H1 l_remle p_wald",
}


def _file(s: dict, kind: str, drop: tuple[str, ...] = (), name: str = "") -> Path:
    head, rows = HEADERS[kind].split(), _rows(s, kind)
    keep = [i for i, h in enumerate(head) if h not in drop]
    sep = " " if kind in ("regenie", "cojo") else "\t"
    path = s["d"] / f"{kind}{name}.txt"
    path.write_text("\n".join(sep.join(r[i] for i in keep) for r in [head, *rows]) + "\n")
    return path


@pytest.mark.parametrize("kind", FORMATS)
def test_every_format_gives_the_same_effects_in_the_right_direction(study, kind):
    ss = apsidal.read_sumstats(_file(study, kind))
    assert len(ss["variants"]) == P
    h = apsidal.harmonize_sumstats_ld(ss, apsidal.read_plink(study["d"] / "panel")["variants"])
    assert len(h["z"]) == P and h["variant_ids"] == [v[1] for v in study["variants"]]
    np.testing.assert_allclose(h["beta"], study["beta"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(h["se"], study["se"], rtol=1e-6)
    np.testing.assert_allclose(h["z"], study["beta"] / study["se"], rtol=1e-6, atol=1e-6)
    if "N" in HEADERS[kind].upper().split() or "OBS_CT" in HEADERS[kind]:
        assert np.all(h["n"] == N)
    if kind != "plink2_logistic":
        np.testing.assert_allclose(h["eaf"], study["freq"], atol=1e-6)


@pytest.mark.parametrize("kind", FORMATS)
def test_every_format_from_the_command_line_to_the_exports(study, kind):
    if not _native.native_available() and kind != FORMATS[0]:
        pytest.skip("the sampler is slow without native code; the test above compares its input for every format")
    d = study["d"]
    out = d / f"fm_{kind}.json"
    extra = ["--gentropy"] if importlib.util.find_spec("pyarrow") is not None else []
    assert main(["finemap", "--sumstats", str(_file(study, kind)), "--ld", str(d / "panel.bed"), "--out", str(out), "--finngen", *extra]) == 0
    fm = json.loads(out.read_text())
    sets = [set(c["indices"]) for c in fm["credible_sets"]]
    assert len(sets) == 3 and all(any(j in s for s in sets) for j in CAUSAL)
    lines = [ln.split("\t") for ln in (d / f"fm_{kind}.snp").read_text().splitlines()]
    col = {h: i for i, h in enumerate(lines[0])}
    prob, mean, sd = (np.array([float(r[col[k]]) for r in lines[1:]]) for k in ("prob", "mean", "sd"))
    for j, truth in CAUSAL.items():  # all of the signal around a causal variant: its effect per allele
        near = np.arange(max(j - 15, 0), j + 16)
        assert abs(np.sum(mean[near]) - truth) < 0.15 and np.sum(prob[near]) > 0.9
        assert np.all(sd[near] < 0.4)
    assert all(lines[1 + j][col["allele1"]] == v[4] and lines[1 + j][col["allele2"]] == v[3] for j, v in enumerate(study["variants"]))
    pq = pytest.importorskip("pyarrow.parquet")
    loci = pq.read_table(d / f"fm_{kind}.parquet").to_pylist()
    ids = {v[1]: j for j, v in enumerate(study["variants"])}
    assert len(loci) == 3
    for locus in loci:
        for r in locus["locus"]:
            truth = study["beta"][ids[r["variantId"]]]
            assert abs(r["beta"] - truth) < 0.2 and np.sign(r["beta"]) == np.sign(truth)


@pytest.mark.parametrize("kind, drop, word", [
    ("regenie", ("ALLELE0",), "other allele"), ("bolt", ("ALLELE0",), "other allele"), ("cojo", ("A2",), "other allele"),
    ("gwas_catalog", ("other_allele",), "other allele"), ("gwas_catalog", ("effect_allele",), "effect allele"),
    ("plink2_linear", ("REF", "ALT", "OMITTED"), "other allele"),
])
def test_a_missing_allele_is_an_error_and_not_a_guess(study, kind, drop, word):
    f = _file(study, kind, drop, "_short")
    with pytest.raises(ValueError, match=word):
        apsidal.harmonize_sumstats_ld(apsidal.read_sumstats(f), apsidal.read_plink(study["d"] / "panel")["variants"])
    with pytest.raises(ValueError, match=word):
        main(["finemap", "--sumstats", str(f), "--ld", str(study["d"] / "panel.bed"), "--out", str(study["d"] / "no.json")])


def test_allele_matching_never_assumes_a_direction():
    for alleles in (("", "A", "G", "A"), ("G", "", "G", "A"), ("G", "A", "", "A"), ("G", "A", "G", "")):
        with pytest.raises(ValueError, match="allele"):
            _match_allele_sign(*alleles)
    ss = {"variants": [{"chr": "1", "pos": 1, "rsid": "a", "ref": "", "alt": "G"}, {"chr": "1", "pos": 2, "rsid": "b", "ref": "A", "alt": "G"}], "z": [1.0, 2.0]}
    panel = [{"chr": "1", "pos": 1, "rsid": "a", "ref": "A", "alt": "G"}, {"chr": "1", "pos": 2, "rsid": "b", "ref": "G", "alt": "A"}]
    h = apsidal.harmonize_sumstats_ld(ss, panel)  # one variant without alleles is left out, the others stay
    assert h["variant_ids"] == ["b"] and h["z"].tolist() == [-2.0]


def _read(tmp_path: Path, text: str):
    f = tmp_path / "s.tsv"
    f.write_text(text)
    return apsidal.read_sumstats(f)


def test_effect_alleles_of_plink2_saige_and_metal(tmp_path):
    ss = _read(tmp_path, "#CHROM\tPOS\tID\tREF\tALT\tA1\tTEST\tOBS_CT\tBETA\tSE\tT_STAT\tP\n1\t5\tr1\tA\tG\tA\tADD\t9\t.1\t.01\t10\t0\n1\t6\tr2\tA\tG,T\tT\tADD\t9\t.1\t.01\t10\t0\n1\t7\tr3\tA\tG,T\tA\tADD\t9\t.1\t.01\t10\t0\n")
    assert [(v["alt"], v["ref"]) for v in ss["variants"]] == [("A", "G"), ("T", "A"), ("A", "G,T")]
    with pytest.raises(ValueError, match="neither REF"):
        _read(tmp_path, "#CHROM\tPOS\tID\tREF\tALT\tA1\tBETA\tSE\n1\t5\tr1\tA\tG\tC\t.1\t.01\n")
    row = "\t1\t5\tC\tT\t0.2\t0.1"
    saige = _read(tmp_path, "SNPID\tCHR\tPOS\tAllele1\tAllele2\tBETA\tSE\tTstat\nr1" + row + "\t20\n")
    metal = _read(tmp_path, "MarkerName\tCHR\tPOS\tAllele1\tAllele2\tEffect\tStdErr\nr1" + row + "\n")
    assert (saige["variants"][0]["alt"], saige["variants"][0]["ref"]) == ("T", "C") and saige["z"].tolist() == [2.0]
    assert (metal["variants"][0]["alt"], metal["variants"][0]["ref"]) == ("C", "T") and metal["z"].tolist() == [2.0]
    named = _read(tmp_path, "MarkerName\tAllele1\tAllele2\tWeight\tZscore\tP-value\tDirection\nchr2:77:a:g\ta\tg\t9\t-3.5\t0\t-\n")
    assert (named["variants"][0]["chr"], named["variants"][0]["pos"]) == ("2", 77) and named["z"].tolist() == [-3.5]


def test_odds_ratios_and_missing_standard_errors(tmp_path):
    head = "CHR\tBP\tSNP\tA1\tA2\tOR\tSE\n"
    ss = _read(tmp_path, head + "1\t5\tr1\tA\tG\t2\t0.1\n1\t6\tr2\tA\tG\tNA\tNA\n")
    np.testing.assert_allclose(ss["beta"], [np.log(2.0), np.nan])
    np.testing.assert_allclose(ss["z"], [np.log(2.0) / 0.1, np.nan])
    for bad in ("0", "-1.2", "inf"):
        with pytest.raises(ValueError, match="odds ratios must be finite and positive"):
            _read(tmp_path, head + f"1\t5\tr1\tA\tG\t{bad}\t0.1\n")
    with pytest.raises(ValueError, match="odds ratio but no standard error"):
        _read(tmp_path, "CHR\tBP\tSNP\tA1\tA2\tOR\tP\n1\t5\tr1\tA\tG\t2\t0.1\n")
    with pytest.raises(ValueError, match="beta but no standard error"):
        _read(tmp_path, "CHR\tBP\tSNP\tA1\tA2\tBETA\tP\n1\t5\tr1\tA\tG\t2\t0.1\n")
    with pytest.raises(ValueError, match="no additive one"):
        _read(tmp_path, "CHR\tBP\tSNP\tA1\tA2\tTEST\tBETA\tSE\n1\t5\tr1\tA\tG\tDOM\t2\t1\n1\t5\tr1\tA\tG\tSEX\t2\t1\n")


def test_results_keep_standard_errors_for_effects_per_allele(tmp_path):
    p, rng = 30, np.random.default_rng(5)
    R = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    se = rng.uniform(0.01, 0.05, p)
    z = 9.0 * R[:, 12] + np.linalg.cholesky(R) @ rng.standard_normal(p)
    mean = lambda res, **k: np.array([ln.split("\t")[7] for ln in Path(res.to_finngen(tmp_path / "x", **k)["snp"]).read_text().splitlines()[1:]])
    a, b, c = apsidal.finemap(beta=z * se, se=se, R=R, seed=1), apsidal.finemap(z, R, se=se, seed=1), apsidal.finemap(z, R, seed=1)
    np.testing.assert_allclose(a.se, se, rtol=1e-15)
    assert np.array_equal(a.se, b.se) and c.se is None
    np.testing.assert_allclose(mean(a).astype(float), a.beta_mean * se, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(mean(c).astype(float), c.beta_mean, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(mean(c, se=se).astype(float), mean(b).astype(float), rtol=1e-4)
    mask = np.arange(p) != 3
    m = apsidal.finemap(beta=z * se, se=se, R=R, mask=mask, seed=1)
    assert np.isnan(m.se[3]) and np.array_equal(m.se[mask], a.se[mask]) and mean(m)[3] == "NA"
    two = apsidal.finemap_multi_ancestry([z, z], [R, R], se_list=[se, 3 * se], seed=1)
    np.testing.assert_allclose(two.se, 1.5 * se)  # the same effect per allele gives z-scores 1/se and 1/3 of that
    assert apsidal.finemap_multi_ancestry(None, [R, R], beta_list=[z * se, z * se], se_list=[se, se], seed=1).se is not None
    one = apsidal.finemap_insample(z, R, se=se, seed=1)
    np.testing.assert_allclose(mean(one).astype(float), one.beta_mean * se, rtol=1e-4, atol=1e-12)
    for bad in (se[:-1], -se):
        with pytest.raises(ValueError, match="se must be"):
            apsidal.finemap(z, R, se=bad)
        with pytest.raises(ValueError, match="se must be"):
            apsidal.finemap_insample(z, R, se=bad)
    with pytest.raises(ValueError, match="se must be"):
        c.to_finngen(tmp_path / "y", se=se[:-1])


def test_an_infinite_standard_error_next_to_a_statistic_is_a_missing_one(tmp_path):
    """As PLINK 2 writes it where a regression does not converge. The file starts with a byte order mark."""
    p, rng = 12, np.random.default_rng(2)
    R = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    beta = 0.8 * R[:, 6] + 0.02 * rng.standard_normal(p)
    stats = [f"{b:.6f}\t0.1\t{b / 0.1:.6f}" for b in beta]
    stats[2] = "0\tInf\t0"
    rows = [f"1\t{10 + j}\tr{j}\tA\tG\tG\tADD\t900\t{s}\t0.5" for j, s in enumerate(stats)]
    (tmp_path / "s.tsv").write_text("\ufeff#CHROM\tPOS\tID\tREF\tALT\tA1\tTEST\tOBS_CT\tBETA\tSE\tT_STAT\tP\n" + "\n".join(rows) + "\n", encoding="utf-8")
    np.savetxt(tmp_path / "ld.txt", R)
    ss = apsidal.read_sumstats(tmp_path / "s.tsv")
    assert np.isnan(ss["se"][2]) and ss["z"][2] == 0.0 and ss["variants"][0]["chr"] == "1"
    assert main(["finemap", "--sumstats", str(tmp_path / "s.tsv"), "--ld", str(tmp_path / "ld.txt"), "--out", str(tmp_path / "o.json")]) == 0
    se = json.loads((tmp_path / "o.json").read_text())["se"]
    assert se[2] is None and se[3] == 0.1


def _exported(res, tmp_path: Path) -> tuple[list[str], np.ndarray]:
    """Effects per allele in the FinnGen file, and (NaN for none) of the one signal at its place in the Open Targets file."""
    snp = [ln.split("\t") for ln in Path(res.to_finngen(tmp_path / "x")["snp"]).read_text().splitlines()]
    pq = pytest.importorskip("pyarrow.parquet")
    loci = pq.read_table(res.to_gentropy_parquet(tmp_path / "x.parquet")).to_pylist()
    first = max(loci[0]["locus"], key=lambda r: r["posteriorProbability"])["beta"]
    return [r[snp[0].index("mean")] for r in snp[1:]], np.array(np.nan if first is None else first)


@pytest.mark.parametrize("rho", [0.0, 0.8])
@pytest.mark.parametrize("cohorts, having", [(2, 2), (2, 1), (4, 1), (4, 4)])
def test_effects_per_allele_of_several_cohorts_are_right_or_left_out(tmp_path, rho, cohorts, having):
    p, j = 20, 8
    R = np.eye(p) if rho == 0 else rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    ses = [np.full(p, 0.05 * (1 + (m % 2) / 2)) for m in range(cohorts)]
    zs = [0.5 / s[0] * R[:, j] for s in ses]
    for m in range(having, cohorts):
        zs[m] = zs[m].copy()
        zs[m][j] = np.nan
    res = apsidal.finemap_multi_ancestry(zs, [R] * cohorts, se_list=ses, seed=1)
    assert res.pip[j] > 0.9
    mean, beta = _exported(res, tmp_path)
    if having == cohorts:
        assert abs(float(mean[j]) - 0.5) < 0.03 and abs(beta - 0.5) < 0.03
    else:
        assert np.isnan(res.se[j]) and mean[j] == "NA" and np.isnan(beta)
        assert np.all(np.isfinite(np.delete(res.se, j)))


def test_cohorts_without_a_standard_error_or_without_data(tmp_path):
    p = 20
    R, se = np.eye(p), np.full(p, 0.05)
    z = np.zeros(p)
    z[8] = 10.0
    gap = se.copy()
    gap[8] = np.nan
    res = apsidal.finemap_multi_ancestry([z, z], [R, R], se_list=[se, gap], seed=1)
    assert np.isnan(res.se[8]) and res.se[7] == pytest.approx(0.05) and _exported(res, tmp_path)[0][8] == "NA"
    alone = apsidal.finemap_multi_ancestry([z, z], [R, R], se_list=[se, se], masks=[z == z, z != z], seed=1)  # no data in one: it does not count
    np.testing.assert_allclose(alone.se, se)
    assert abs(float(_exported(alone, tmp_path)[0][8]) - 0.5) < 0.03
    with pytest.raises(ValueError, match="se_list has 1 cohorts, z_list 2"):
        apsidal.finemap_multi_ancestry([z, z], [R, R], se_list=[se], seed=1)


def test_standard_errors_through_the_multi_ancestry_command(tmp_path):
    p, j = 20, 8
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    np.savetxt(tmp_path / "ld.txt", R)
    args = []
    for name, se, swap in (("a", 0.05, False), ("b", 0.08, True)):  # the second file counts the other allele
        b = 0.5 * R[:, j] * (-1 if swap else 1)
        alleles = "G\tA" if swap else "A\tG"
        (tmp_path / name).write_text("CHR\tBP\tSNP\tEA\tOA\tBETA\tSE\n" + "".join(f"1\t{i}\tr{i}\t{alleles}\t{b[i]:.8f}\t{se}\n" for i in range(p)))
        args.append(str(tmp_path / name))
    ld = str(tmp_path / "ld.txt")
    assert main(["multi-ancestry", "--sumstats", *args, "--ld", ld, ld, "--out", str(tmp_path / "m.json")]) == 0
    out = json.loads((tmp_path / "m.json").read_text())
    np.testing.assert_allclose(out["se"], 2 / (1 / 0.05 + 1 / 0.08))
    assert abs(out["beta_mean"][j] * out["se"][j] - 0.5) < 0.03
    z = [0.5 * R[:, j] / se for se in (0.05, 0.08)]
    res = apsidal.finemap_multi_ancestry(z, [R, R], se_list=[np.full(p, 0.05), np.full(p, 0.08)], seed=1)
    assert float(_exported(res, tmp_path)[0][j]) == pytest.approx(out["beta_mean"][j] * out["se"][j], rel=1e-3)
    (tmp_path / "b").write_text("CHR\tBP\tSNP\tEA\tOA\tZ\n" + "".join(f"1\t{i}\tr{i}\tG\tA\t{-6.25 * R[i, j]:.8f}\n" for i in range(p)))
    assert main(["multi-ancestry", "--sumstats", *args, "--ld", ld, ld, "--out", str(tmp_path / "m.json")]) == 0
    assert json.loads((tmp_path / "m.json").read_text())["se"] is None  # one file has none


def _panel(tmp_path: Path, name: str, freq: list[float], pairs: list[tuple[str, str]], seed: int, n: int = 400) -> tuple[np.ndarray, list[dict]]:
    X = np.random.default_rng(seed).binomial(2, freq, (n, len(freq))).astype(float)
    _write_bed(tmp_path / name, X, [("1", f"rs{j}", 100 + j, *a) for j, a in enumerate(pairs)])
    return X, apsidal.read_plink(tmp_path / name)["variants"]


def test_panels_know_their_allele_frequencies(tmp_path):
    X, variants = _panel(tmp_path, "a", [0.2, 0.5, 0.9], [("A", "T"), ("C", "G"), ("A", "G")], 1)
    np.testing.assert_allclose([v["eaf"] for v in variants], X.mean(axis=0) / 2)
    head = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tp\tq\tr\n"
    (tmp_path / "x.vcf").write_text(head + "1\t5\ta\tA\tT\t.\t.\t.\tGT\t0/1\t1|1\t./.\nX\t6\tb\tA\tG\t.\t.\t.\tGT:DS\t1:0.9\t0/1:1.2\t0:0\n1\t7\tc\tA\tG\t.\t.\t.\tGT\t.\t.\t.\n1\t8\td\tA\tG\t.\t.\t.\tGT:DS\t.:1.2\t0/1:1.4\t.:.\n")
    got = [v["eaf"] for v in apsidal.read_vcf(tmp_path / "x.vcf")["variants"]]
    np.testing.assert_allclose(got, [0.75, 2.1 / 4, np.nan, 2.6 / 4])  # last: a dosage of a call written as a single dot


def test_the_strand_of_palindromic_variants_is_read_from_the_frequencies(tmp_path):
    """A study on the other strand names the alleles of A/T and C/G variants the wrong way round: only the frequencies show it."""
    X, variants = _panel(tmp_path, "a", [0.2, 0.8, 0.5, 0.2], [("A", "T"), ("C", "G"), ("A", "T"), ("A", "G")], 1)
    text = "CHR\tBP\tSNP\tEA\tOA\tBETA\tSE\tEAF\n"
    rows = [("T", "A", 0.2), ("C", "G", 0.8), ("A", "T", 0.5), ("T", "C", 0.2)]  # first and last: other strand; third: cannot be told
    full = _read(tmp_path, text + "".join(f"1\t{100 + j}\trs{j}\t{a}\t{b}\t0.5\t0.1\t{q}\n" for j, (a, b, q) in enumerate(rows)))
    h = apsidal.harmonize_sumstats_ld(full, variants)
    assert h["variant_ids"] == ["rs0", "rs1", "rs3"] and h["signs"].tolist() == [1, 1, 1]
    bare = _read(tmp_path, text.replace("\tEAF", "") + "".join(f"1\t{100 + j}\trs{j}\t{a}\t{b}\t0.5\t0.1\n" for j, (a, b, _) in enumerate(rows)))
    with pytest.warns(UserWarning, match="3 A/T or C/G variants matched without allele frequencies"):
        h = apsidal.harmonize_sumstats_ld(bare, variants)
    assert h["variant_ids"] == ["rs0", "rs1", "rs2", "rs3"] and h["signs"].tolist() == [-1, 1, 1, 1]  # no frequencies in the study: as written


def test_panels_of_two_ancestries_are_matched_by_alleles_and_not_by_frequency(tmp_path):
    out, z, R = tmp_path / "o.json", [0.3, 0.1, 9.0, -0.2, 0.4, 0.2], []
    for name, q, seed in (("a", 0.25, 1), ("b", 0.75, 2)):
        R.append(np.corrcoef(_panel(tmp_path, name, [q] * 6, [("A", "T")] * 6, seed)[0].T))
        (tmp_path / f"{name}.tsv").write_text("CHR\tBP\tSNP\tEA\tOA\tZ\tEAF\n" + "".join(f"1\t{100 + j}\trs{j}\tA\tT\t{x}\t{q}\n" for j, x in enumerate(z)))
    files = [str(tmp_path / n) for n in ("a.tsv", "b.tsv", "a.bed", "b.bed")]
    assert main(["multi-ancestry", "--sumstats", *files[:2], "--ld", *files[2:], "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    direct = apsidal.finemap_multi_ancestry([np.array(z)] * 2, R, seed=1)
    np.testing.assert_allclose(res["beta_mean"], direct.beta_mean, atol=1e-6)


def test_no_variant_in_common_with_the_panel_is_an_error(tmp_path):
    _, variants = _panel(tmp_path, "a", [0.3, 0.4], [("A", "G"), ("C", "T")], 1)
    other = _read(tmp_path, "CHR\tBP\tSNP\tEA\tOA\tZ\n1\t900\tx1\tA\tG\t3\n1\t901\tx2\tC\tT\t1\n")
    with pytest.raises(ValueError, match="no variant of the summary statistics matches the LD panel"):
        apsidal.harmonize_sumstats_ld(other, variants)
