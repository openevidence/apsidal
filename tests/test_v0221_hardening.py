"""Wrong input is refused, files hold what their names say, and nothing that was asked for is ignored in silence."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal._cli import main

P = 40
R = 0.8 ** np.abs(np.subtract.outer(np.arange(P), np.arange(P)))
Z = 8.0 * R[:, 12] + np.linalg.cholesky(R) @ np.random.default_rng(3).standard_normal(P)
IX = np.arange(P)


def _with(i: int, j: int, value: float, both: bool) -> np.ndarray:
    M = R.copy()
    M[i, j] = value
    if both:
        M[j, i] = value
    return M


def _cohort(z=Z, M=R, d=None):
    return apsidal.fit_cohorts([apsidal.Same(IX, z, np.full(P, 100.0) if d is None else d, M)], P, seed=1)


FUNCTIONS = {
    "finemap": lambda M: apsidal.finemap(Z, M),
    "sparse": lambda M: apsidal.finemap(Z, sp.csr_matrix(M)),
    "insample": lambda M: apsidal.finemap_insample(Z, M),
    "coloc": lambda M: apsidal.coloc(Z, Z, M),
    "coloc_R2": lambda M: apsidal.coloc(Z, Z, R, R2=M),
    "multi_ancestry": lambda M: apsidal.finemap_multi_ancestry([Z, Z], [R, M]),
    "Same": lambda M: _cohort(M=M),
    "Others": lambda M: apsidal.fit_cohorts([apsidal.Others(IX, Z, np.full(P, 100.0), apsidal.CohortMatrix(M, None, n=500))], P, seed=1),
}
BAD_LD = {
    "zero": (np.zeros((P, P)), "no variant that varies"),
    "beyond_one": (_with(1, 2, 1.5, True), r"must lie in \[-1, 1\]"),
    "not_symmetric": (_with(0, 5, -0.4, False), "must be symmetric"),
    "negative": (-R, "negative values on its diagonal"),
}


@pytest.mark.parametrize("kind", BAD_LD)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_function_refuses_a_matrix_that_is_no_ld(name: str, kind: str) -> None:
    M, message = BAD_LD[kind]
    with pytest.raises(ValueError, match=message):
        FUNCTIONS[name](M)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_ld_in_single_precision_or_rounded_is_accepted(name: str) -> None:
    G = np.random.default_rng(1).standard_normal((20_000, P)).astype(np.float32)
    G[:, 1:] += G[:, :-1]
    G[:, 7] = G[:, 6]
    G = (G - G.mean(0)) / G.std(0)
    M = G.T @ G / np.float32(len(G))
    FUNCTIONS[name](M)
    FUNCTIONS[name](np.round(R, 4))
    if name != "insample":  # |r| of variants in perfect LD, in single precision with very many people
        FUNCTIONS[name](_with(1, 2, 1.0005, True))


def test_wrong_values_far_from_the_first_block_are_found() -> None:
    p = 1100
    for i, j in ((3, 1090), (1090, 3), (700, 710)):
        M = np.eye(p)
        M[i, j] = 0.4
        with pytest.raises(ValueError, match="must be symmetric"):
            apsidal.finemap(np.zeros(p), M)


@pytest.mark.parametrize("name", ["finemap", "insample", "coloc", "multi_ancestry", "cohorts", "others"])
@pytest.mark.parametrize("value", [math.inf, -math.inf, 1e150])
def test_infinite_and_absurd_z_scores_are_refused(name: str, value: float) -> None:
    z = Z.copy()
    z[10] = value
    run = {
        "finemap": lambda: apsidal.finemap(z, R),
        "insample": lambda: apsidal.finemap_insample(z, R),
        "coloc": lambda: apsidal.coloc(Z, z, R),
        "multi_ancestry": lambda: apsidal.finemap_multi_ancestry([Z, z], [R, R]),
        "cohorts": lambda: _cohort(z=z),
        "others": lambda: apsidal.Others(IX, z, np.full(P, 100.0), apsidal.CohortMatrix(R, None, n=500)),
    }[name]
    with pytest.raises(ValueError, match="finite|cannot be a z-score"):
        run()


def test_very_large_z_scores_give_finite_results() -> None:
    for top in (1e6, 1e40, 9e74):
        z = Z.copy()
        z[10] = top
        for res in (apsidal.finemap(z, R), apsidal.finemap_insample(z, R)):
            assert np.isfinite(res.pip).all() and np.isfinite(res.beta_mean).all(), top


def test_a_cohort_without_information_says_why() -> None:
    with pytest.raises(ValueError, match="d .* is 0 for every variant"):
        _cohort(d=np.zeros(P))


@pytest.mark.parametrize("call", [
    lambda d: apsidal.finemap(Z, R, device=d),
    lambda d: apsidal.finemap_batch([{"z": Z, "R": R}], device=d),
    lambda d: apsidal.finemap_multi_ancestry([Z], [R], device=d),
    lambda d: apsidal.finemap_insample(Z, R, device=d),
    lambda d: apsidal.finemap_qtl(np.random.default_rng(0).standard_normal((50, 5)), np.arange(50.0), device=d),
    lambda d: apsidal.coloc(Z, Z, R, device=d),
    lambda d: apsidal.prepare_spectral_ld(R, device=d),
])
def test_a_gpu_is_refused_and_not_ignored(call) -> None:
    with pytest.raises(ValueError, match="runs on the CPU only"):
        call("cuda")
    call("cpu")


def _loose() -> tuple[np.ndarray, np.ndarray]:
    """Two variants with the same z, linked to each other at r = 0.45 through a third: neither can be left out."""
    M = np.array([[1.0, 0.45, 0.85], [0.45, 1.0, 0.85], [0.85, 0.85, 1.0]])
    B = np.eye(30)
    B[:3, :3] = M
    z = np.random.default_rng(5).standard_normal(30)
    z[:3] = [6.0, 6.0, 6.2]
    return z, B


@pytest.mark.parametrize("masked", [False, True])
def test_min_purity_leaves_out_loosely_linked_sets_only(masked: bool) -> None:
    z, B = _loose()
    z = np.concatenate([z, Z])
    M = np.zeros((len(z), len(z)))
    M[:30, :30], M[30:, 30:] = B, R
    if masked:
        z[20] = np.nan
    every, pure = apsidal.finemap(z, M, seed=1), apsidal.finemap(z, M, seed=1, min_purity=0.5)
    keep = [i for i, s in enumerate(every.credible_sets) if s["purity"] >= 0.5]
    assert 0 < len(keep) < len(every.credible_sets), [(s["purity"], s["size"]) for s in every.credible_sets]
    assert pure.credible_sets == [every.credible_sets[i] for i in keep] and pure.diagnostics["low_purity_sets"] == len(every.credible_sets) - len(keep)
    for name in ("alpha", "mu", "mu2", "lbf", "lbf_variable"):  # one row per set
        np.testing.assert_array_equal(getattr(pure, name), getattr(every, name)[keep])
    np.testing.assert_array_equal(pure.pip, every.pip)
    if not masked:
        batch = apsidal.finemap_batch([{"z": z, "R": M, "min_purity": 0.5}], seed=1)["results"][0]
        assert batch.credible_sets == pure.credible_sets
    with pytest.raises(ValueError, match="min_purity"):
        apsidal.finemap(z, M, min_purity=1.5)


@pytest.mark.parametrize("fit", [apsidal.finemap, apsidal.finemap_insample, lambda z, M: apsidal.finemap_multi_ancestry([z, z], [M, M])])
def test_effects_have_a_standard_deviation_wherever_they_can_be(fit) -> None:
    res = fit(Z, R)
    sd = np.asarray(res.to_dataframe()["beta_sd"], dtype=float)
    assert np.all(sd[res.pip > 0.0] > 0.0) and np.all(sd[res.pip == 0.0] == 0.0)
    lead = int(np.argmax(res.pip))
    # one signal: Var = E[Var | there] + Var of the mean
    q, m = res.pip, res.beta_mean
    assert np.all(sd**2 >= m**2 * (1.0 / np.where(q > 0, q, 1.0) - 1.0) - 1e-9) and 0.3 < sd[lead] < 4.0


# Files -------------------------------------------------------------------------------------------------------------------------------

def _files(d: Path) -> dict[str, str]:
    np.save(d / "ld.npy", R)
    (d / "ss.tsv").write_text("CHR\tBP\tSNP\tREF\tALT\tZ\n" + "".join(f"1\t{1000 + i}\trs{i}\tA\tG\t{z:.6f}\n" for i, z in enumerate(Z)))
    X = np.random.default_rng(2).standard_normal((120, 12))
    np.save(d / "x.npy", X)
    np.save(d / "y.npy", 0.9 * X[:, 4] + np.random.default_rng(4).standard_normal(120))
    assert main(["finemap", "--sumstats", str(d / "ss.tsv"), "--ld", str(d / "ld.npy"), "--out", str(d / "fm.json")]) == 0
    (d / "genes.tsv").write_text("gene_id\ttss\tstart\tend\nG1\t1012\t1012\t2000\nG2\t90000\t90000\t95000\n")
    return {k: str(d / k) for k in ("ld.npy", "ss.tsv", "x.npy", "y.npy", "fm.json", "genes.tsv")}


def _commands(f: dict[str, str]) -> dict[str, list[str]]:
    return {
        "finemap": ["finemap", "--sumstats", f["ss.tsv"], "--ld", f["ld.npy"]],
        "multi-ancestry": ["multi-ancestry", "--sumstats", f["ss.tsv"], f["ss.tsv"], "--ld", f["ld.npy"], f["ld.npy"]],
        "coloc": ["coloc", "--sumstats1", f["ss.tsv"], "--sumstats2", f["ss.tsv"], "--ld", f["ld.npy"]],
        "link-genes": ["link-genes", "--finemap-json", f["fm.json"], "--genes", f["genes.tsv"]],
        "finemap-qtl": ["finemap-qtl", "--genotypes", f["x.npy"], "--expr", f["y.npy"]],
    }


def _strict(text: str):
    def refuse(name: str):
        raise AssertionError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("command", ["finemap", "multi-ancestry", "coloc", "link-genes", "finemap-qtl"])
def test_the_output_goes_where_and_as_it_is_asked_for(command: str, tmp_path, capsys, monkeypatch) -> None:
    args = _commands(_files(tmp_path))[command]
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    capsys.readouterr()
    assert main([*args, "--out", "-"]) == 0
    first = _strict(capsys.readouterr().out)
    assert not list(work.iterdir())
    for name in ("new/folder/a.json", "b.json.gz", "c.txt"):
        assert main([*args, "--out", name]) == 0
        raw = Path(name).read_bytes()
        assert (raw[:2] == b"\x1f\x8b") == name.endswith(".gz")
        assert _strict((gzip.decompress(raw) if name.endswith(".gz") else raw).decode()) == first
    assert sorted(p.name for p in work.rglob("*") if p.is_file()) == ["a.json", "b.json.gz", "c.txt"]
    assert capsys.readouterr().out == ""


def test_companion_files_are_named_after_the_output(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    args = _commands(_files(tmp_path))["finemap"]
    for out, base in (("r1", "r1"), ("r2.json", "r2"), ("r3.json.gz", "r3"), ("r4.txt", "r4.txt")):
        assert main([*args, "--out", str(tmp_path / out), "--finngen", "--gentropy"]) == 0
        assert all((tmp_path / (base + e)).exists() for e in (".snp", ".cred", ".parquet")), out
    assert (tmp_path / "r1.json").exists() and not (tmp_path / "r1").exists()
    with pytest.raises(ValueError, match="cannot be -"):
        main([*args, "--out", "-", "--finngen"])


def test_parquet_without_pyarrow_is_not_replaced_in_silence(tmp_path, monkeypatch) -> None:
    f = _files(tmp_path)
    res = apsidal.finemap(Z, R)
    monkeypatch.setitem(__import__("sys").modules, "pyarrow", None)
    with pytest.warns(UserWarning, match=r"apsidal\[parquet\]"):
        assert res.to_gentropy_parquet(tmp_path / "g.parquet").endswith("g.jsonl")
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None)
    with pytest.raises(ImportError, match=r"apsidal\[parquet\]"):
        main([*_commands(f)["finemap"], "--out", str(tmp_path / "p.json"), "--gentropy"])
    assert not (tmp_path / "p.json").exists()


@pytest.mark.parametrize("head", ["gene_id\ttss", "gene\ttss", "Gene_Name\tTSS", "symbol\ttss", "tss,gene_id"])
def test_gene_tables_with_the_usual_names(head: str, tmp_path) -> None:
    f = _files(tmp_path)
    order = (lambda g, t: f"{t},{g}") if "," in head else (lambda g, t: f"{g}\t{t}")
    Path(f["genes.tsv"]).write_text("\n".join([head, order("NEAR", 1012), order("FAR", 900000)]) + "\n")
    assert main([*_commands(f)["link-genes"], "--out", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text())["gene_scores"][0]["gene_id"] == "NEAR"


@pytest.mark.parametrize("text, message", [
    ("", "is empty"), ("gene_id\ttss\n", "lists no gene"), ("name\ttss\nA\t1\n", "needs a header with gene_id"),
    ("gene_id\ttss\nA\n", "line 2: 1 fields"), ("gene_id\ttss\nA\tnear\n", "must be numbers"),
])
def test_wrong_gene_tables_are_explained(text: str, message: str, tmp_path) -> None:
    f = _files(tmp_path)
    Path(f["genes.tsv"]).write_text(text)
    with pytest.raises(ValueError, match=message):
        main([*_commands(f)["link-genes"], "--out", str(tmp_path / "v.json")])


def test_expression_tables_are_matched_by_name(tmp_path) -> None:
    f = _files(tmp_path)
    y, ids = np.load(f["y.npy"]), [f"s{i}" for i in range(120)]
    want = apsidal.finemap_qtl(np.load(f["x.npy"]), y, seed=1).pip
    assert want[4] > 0.9
    (tmp_path / "ids.txt").write_text("\n".join(ids))
    order = np.random.default_rng(0).permutation(120)
    (tmp_path / "e.tsv").write_text("person\tG0\tG1\n" + "".join(f"{ids[i]}\t{float(-y[i] ** 2)!r}\t{float(y[i])!r}\n" for i in order))
    args = ["finemap-qtl", "--genotypes", f["x.npy"], "--expr", str(tmp_path / "e.tsv"), "--out", str(tmp_path / "q.json")]
    assert main([*args, "--gene", "G1", "--sample-ids", str(tmp_path / "ids.txt")]) == 0
    np.testing.assert_allclose(json.loads((tmp_path / "q.json").read_text())["pip"], want, atol=1e-12)
    with pytest.raises(ValueError, match="--sample-ids"):
        main([*args, "--gene", "G1"])
    with pytest.raises(ValueError, match="name one of its genes"):
        main([*args, "--gene", "G9", "--sample-ids", str(tmp_path / "ids.txt")])
    (tmp_path / "ids.txt").write_text("\n".join(["other", *ids[1:]]))
    with pytest.raises(ValueError, match="lacks 1 of the 120 people"):
        main([*args, "--gene", "G1", "--sample-ids", str(tmp_path / "ids.txt")])


def test_the_rank_transform_is_applied_to_arrays_too() -> None:
    X = np.random.default_rng(2).standard_normal((120, 12))
    y = X[:, 4] + np.random.default_rng(4).standard_normal(120)
    a, b = (apsidal.finemap_qtl(X, v, rank_int=True, seed=1).pip for v in (y, np.exp(3.0 * y)))
    np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("sep", [",", "\t", " "])
def test_quoted_summary_statistics(sep: str, tmp_path) -> None:
    rows = [["CHR", "BP", "SNP", "REF", "ALT", "BETA", "SE"], ["1", "5", "rs1", "A", "G", "0.2", "0.1"], ["2", "9", "rs2;x" if sep == " " else f"rs2{sep}x", "C", "T", "-0.3", "0.1"]]
    (tmp_path / "s.txt").write_text("\n".join(sep.join(f'"{c}"' for c in r) for r in rows) + "\n")
    ss = apsidal.read_sumstats(tmp_path / "s.txt")
    assert ss["variant_ids"] == [rows[1][2], rows[2][2]] and [v["alt"] for v in ss["variants"]] == ["G", "T"]
    np.testing.assert_allclose(ss["z"], [2.0, -3.0])


def test_every_alt_allele_of_a_vcf_site_is_a_variant_of_its_own(tmp_path) -> None:
    (tmp_path / "m.vcf").write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\td\n"
        "1\t10\trs1\tA\tG,T\t.\t.\t.\tGT\t0/1\t0|2\t1/2\t./.\n"
        "1\t20\t.\tC\tT,G\t.\t.\t.\tGT:DS\t0/1:0.9,0.1\t2/2:0,2\t0/0:0.5\t0/2:.\n"
        "1\t30\trs3\tA\tC\t.\t.\t.\tGT\t0/1\t1/1\t0/0\t0/1\n"
    )
    v = apsidal.read_vcf(tmp_path / "m.vcf")
    assert v["variant_ids"] == ["rs1:A:G", "rs1:A:T", "1:20:C:T", "1:20:C:G", "rs3"]
    assert [x["alt"] for x in v["variants"]] == ["G", "T", "T", "G", "C"]
    np.testing.assert_allclose(v["X"].T, [[1, 0, 1, np.nan], [0, 1, 1, np.nan], [0.9, 0, 0, 0], [0.1, 2, 0, 1], [1, 2, 0, 1]])
    np.testing.assert_allclose([x["eaf"] for x in v["variants"]], [2 / 6, 2 / 6, 0.9 / 8, 3.1 / 8, 4 / 8])
