"""Zero-dependency PBX v1 (.pbx) reader & eQTL expression extractor for APSIDAL.

Implements the exact PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
(delegating to `panbiota_atlas.PbxFile` when installed, with optional
`zstandard`/`compression.zstd` and automatic pure-stdlib deflate-raw gene-shard
fallback). Supports local paths and HTTP(S) Range URLs cleanly.
"""
from __future__ import annotations

import base64
import bisect
import json
import math
import os
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_HELD_BACK_KEYS = frozenset({
    "pseudotime", "flow", "branch", "fates",
    "fate_entropy", "cyclic_phase", "growth_rate",
})
_HELD_BACK_BLOCKS = frozenset(_HELD_BACK_KEYS | {f"cell/{k}" for k in _HELD_BACK_KEYS})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, `PbxReader`, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


_MAX_DECOMPRESS_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety ceiling per single block/shard
_MAX_AXIS_DIM = (1 << 31) - 1  # int32 CSR index limit


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0 or raw_size > _MAX_DECOMPRESS_BYTES:
        raise PbxError(f"Invalid unpacked block size {raw_size}")
    try:
        if codec == CODEC_NONE:
            out = bytes(data)
        elif codec == CODEC_DEFLATE:
            dobj = zlib.decompressobj(-15)
            out = dobj.decompress(data, raw_size + 1)
            if len(out) > raw_size:
                raise PbxError(f"Unpacked deflate block exceeds directory size {raw_size}")
            if not dobj.eof:
                out += dobj.flush()
            if not dobj.eof or dobj.unused_data:
                raise PbxError("Malformed or truncated deflate-raw payload")
        elif codec == CODEC_ZSTD:
            out = None
            try:
                from compression import zstd as _py_zstd
                out = _py_zstd.decompress(data)
            except ImportError:
                pass
            except Exception as exc:
                raise PbxError(f"Failed to decompress zstd block: {exc}") from exc
            if out is None:
                try:
                    import zstandard
                except ImportError as exc:
                    raise PbxError(
                        "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                        "(or Python 3.14 `compression.zstd`); install `zstandard` or use gene-shard reads."
                    ) from exc
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
        else:
            raise PbxError(f"Unsupported .pbx codec {codec}")
    except PbxError:
        raise
    except Exception as exc:
        raise PbxError(f"Failed to decompress .pbx block (codec={codec}): {exc}") from exc
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _validate_shard_table(t: Any, n_axis: int, other_axis: int, label: str) -> tuple[list[int], int, int]:
    """Validate PBX shard table geometry & bounds strictly before any allocation or read."""
    if not isinstance(t, dict):
        raise PbxError(f"Missing or malformed {label} shard table")
    for req in ("start", "offset", "size", "raw", "values", "crc", "index_width", "codec"):
        if req not in t:
            raise PbxError(f"Shard table {label!r} missing required key {req!r}")
    if not isinstance(t["start"], list):
        raise PbxError(f"Shard table {label!r} 'start' must be a list")
    starts = [int(x) for x in t["start"]]
    n_sh = len(starts) - 1
    if n_sh < 1:
        if n_axis == 0 and starts == [0]:
            return starts, int(t["index_width"]), int(t["codec"])
        raise PbxError(f"Shard table {label!r} has invalid starts {starts}")
    if starts[0] != 0 or starts[-1] != n_axis:
        raise PbxError(f"Shard table {label!r} starts [{starts[0]}..{starts[-1]}] != [0..{n_axis}]")
    for i in range(n_sh):
        if starts[i + 1] < starts[i]:
            raise PbxError(f"Shard table {label!r} starts non-monotonic at shard {i}: {starts[i]} > {starts[i+1]}")
    for fld in ("offset", "size", "raw", "values", "crc"):
        seq = t[fld]
        if not isinstance(seq, list) or len(seq) != n_sh:
            raise PbxError(f"Shard table {label!r} field {fld!r} length mismatch (expected {n_sh})")
        if fld != "crc" and any(int(v) < 0 for v in seq):
            raise PbxError(f"Shard table {label!r} field {fld!r} contains negative value")
    width = int(t["index_width"])
    codec = int(t["codec"])
    if width not in (2, 4):
        raise PbxError(f"Shard table {label!r} invalid index_width {width}")
    if other_axis > _MAX_AXIS_DIM:
        raise PbxError(f"Shard table {label!r} index axis {other_axis} exceeds int32 limit")
    for i in range(n_sh):
        raw_i = int(t["raw"][i])
        nnz_i = int(t["values"][i])
        rows_i = int(starts[i + 1]) - int(starts[i])
        if raw_i > _MAX_DECOMPRESS_BYTES or 4 * rows_i + nnz_i * (width + 1) > raw_i:
            raise PbxError(
                f"Shard table {label!r} shard {i} impossible geometry: "
                f"rows={rows_i}, nnz={nnz_i}, width={width}, raw={raw_i}"
            )
    return starts, width, codec


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr)
    w = raw.dtype.itemsize
    b = raw.view(np.uint8)
    if w == 1 or b.size == 0:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"Array {spec.get('name')!r} bounds [{at}, {at + size}) out of raw block size {len(raw)}")
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec.get("dtype") not in DTYPES:
        raise PbxError(f"Unsupported array dtype {spec.get('dtype')!r} in {spec.get('name')!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    dims = [int(x) for x in spec["shape"]]
    if any(d < 0 for d in dims):
        raise PbxError(f"Array {spec.get('name')!r} has negative dimension in shape {dims}")
    n_elems = math.prod(dims)
    if n_elems * dt.itemsize != size:
        raise PbxError(f"Array {spec.get('name')!r} shape {dims} product {n_elems} * {dt.itemsize} != {size} bytes")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(tuple(dims)).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, *, max_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated shard payload: need >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(np.sum(sizes, dtype=np.int64)) != nnz:
        raise PbxError(f"Shard row-size sum {int(np.sum(sizes, dtype=np.int64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if max_index is not None and index.size > 0 and int(np.max(index)) >= max_index:
        raise PbxError(f"Shard index {int(np.max(index))} out of bounds (>= {max_index})")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    esc_bytes = b.size - (q + nnz)
    if esc_bytes != 4 * n_esc:
        raise PbxError(f"Shard escape byte count {esc_bytes} != 4 * {n_esc}")
    if n_esc > 0:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) local files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._panbiota: Any = None
        try:
            import panbiota_pbx as _ppbx
            if hasattr(_ppbx, "open_pbx"):
                self._panbiota = _ppbx.open_pbx(s)
        except Exception:
            try:
                import panbiota_atlas as _pa
                if hasattr(_pa, "PbxFile"):
                    self._panbiota = _pa.PbxFile(s)
            except Exception:
                self._panbiota = None

        self._source = None
        try:
            self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, hdr_len, self.flags = int(h[1]), int(h[2]), int(h[3])
            self.n_cells, self.n_genes = int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if hdr_len != HEADER_LENGTH:
                raise PbxError(f"Unsupported PBX header_length {hdr_len} (expected {HEADER_LENGTH})")
            if self.n_cells < 0 or self.n_cells > _MAX_AXIS_DIM or self.n_genes < 0 or self.n_genes > _MAX_AXIS_DIM:
                raise PbxError(f"Invalid PBX matrix dimensions: n_cells={self.n_cells}, n_genes={self.n_genes}")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if (
                self.file_length < HEADER_LENGTH
                or self.data_offset < HEADER_LENGTH
                or self.data_offset > self.file_length
                or dir_offset < HEADER_LENGTH
                or dir_length <= 0
                or dir_offset + dir_length > self.file_length
                or dir_raw <= 0
            ):
                raise PbxError(
                    f"Invalid PBX header bounds: dir=[{dir_offset},+{dir_length}), "
                    f"data_offset={self.data_offset}, file_length={self.file_length}"
                )
            if not s.lower().startswith(("http://", "https://")):
                actual_len = os.path.getsize(s)
                if actual_len < self.file_length:
                    raise PbxError(f"Truncated PBX file: {actual_len} < header file_length {self.file_length}")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except PbxError:
                raise
            except Exception as exc:
                raise PbxError(f"Malformed PBX directory JSON: {exc}") from exc
            if not isinstance(self.directory, dict):
                raise PbxError("PBX directory must be a JSON object")
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            for _k in list(self.meta.keys()):
                if _k in _HELD_BACK_KEYS or str(_k).startswith(_HELD_BACK_PREFIXES):
                    self.meta.pop(_k, None)
            if isinstance(self.meta.get("tools"), dict):
                self.meta["tools"] = {_tk: _tv for _tk, _tv in self.meta["tools"].items() if _tk != "rheon"}
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"] not in _HELD_BACK_BLOCKS
                and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                if not isinstance(c, dict) or "dictionary" not in c:
                    raise PbxError("Malformed PBX counts metadata (missing dictionary)")
                try:
                    raw_dict = base64.b64decode(c["dictionary"])
                except Exception as exc:
                    raise PbxError(f"Malformed PBX counts dictionary base64: {exc}") from exc
                if (len(raw_dict) % 4) != 0 or (len(raw_dict) // 4) > 256:
                    raise PbxError(f"Invalid PBX counts dictionary byte length {len(raw_dict)} (max 1024)")
                d = np.frombuffer(raw_dict, "<f4")
                self._lut[: d.size] = d
            self._gene_names_cache: list[str] | None = None
            self._gene_ids_cache: list[str] | None = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._panbiota is not None and hasattr(self._panbiota, "close"):
            try:
                self._panbiota.close()
            except Exception:
                pass
        if self._source is not None:
            self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(
                f"PBX read [{offset}, {offset + size}) out of file_length {self.file_length}"
            )
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    @property
    def nnz(self) -> int:
        c = self.directory.get("counts") or {}
        t = c.get("genes") or c.get("cells")
        if not t:
            return 0
        return int(sum(int(v) for v in t.get("values", [])))

    def gene_names(self) -> list[str]:
        if self._gene_names_cache is None:
            if "gene/name" in self.blocks:
                self._gene_names_cache = list(next(iter(self._read_block("gene/name").values())))
            else:
                self._gene_names_cache = [f"gene_{i}" for i in range(self.n_genes)]
        return list(self._gene_names_cache)

    def gene_ids(self) -> list[str]:
        if self._gene_ids_cache is None:
            if "gene/id" in self.blocks:
                self._gene_ids_cache = list(next(iter(self._read_block("gene/id").values())))
            else:
                self._gene_ids_cache = self.gene_names()
        return list(self._gene_ids_cache)

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def cell_column(self, name: str) -> Any:
        key = name if name.startswith("cell/") else f"cell/{name}"
        if key not in self.blocks:
            raise KeyError(f"PBX file has no cell column {name!r} (available: {self.cell_columns})")
        b = self.blocks[key]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            codes = np.asarray(arr, dtype=np.int64)
            if codes.size > 0 and (int(codes.min()) < 0 or int(codes.max()) >= cats.size):
                raise PbxError(f"Out-of-bounds category code in block {b['name']!r} (categories={cats.size})")
            return cats[codes]
        return arr

    def resolve_gene(self, gene: str | int) -> tuple[int, str, str]:
        """Resolve a gene symbol, gene ID, or integer row index to `(index, gene_name, gene_id)`."""
        gnames = self.gene_names()
        gids = self.gene_ids()
        if isinstance(gene, (int, np.integer)) and not isinstance(gene, bool):
            idx = int(gene)
            if idx < 0 or idx >= self.n_genes:
                raise IndexError(f"Gene index {idx} out of range [0, {self.n_genes})")
            return idx, gnames[idx], gids[idx]
        g_str = str(gene)
        name_hits = [i for i, nm in enumerate(gnames) if nm == g_str]
        if len(name_hits) == 1:
            idx = name_hits[0]
            return idx, gnames[idx], gids[idx]
        if len(name_hits) > 1:
            raise PbxError(
                f"Ambiguous gene symbol {gene!r}: matched {len(name_hits)} genes "
                f"(indices {name_hits[:5]}); disambiguate using a unique gene/id"
            )
        id_hits = [i for i, gid in enumerate(gids) if gid == g_str]
        if len(id_hits) == 1:
            idx = id_hits[0]
            return idx, gnames[idx], gids[idx]
        if len(id_hits) > 1:
            raise PbxError(
                f"Ambiguous gene ID {gene!r}: matched {len(id_hits)} genes "
                f"(indices {id_hits[:5]}) in PBX gene/id"
            )
        # Version-stripped Ensembl ID match (e.g. ENSG00000123456 vs ENSG00000123456.4)
        g_base = g_str.split(".", 1)[0]
        base_hits = [i for i, gid in enumerate(gids) if gid.split(".", 1)[0] == g_base]
        if len(base_hits) == 1:
            idx = base_hits[0]
            return idx, gnames[idx], gids[idx]
        if len(base_hits) > 1:
            raise PbxError(
                f"Ambiguous version-stripped gene ID {gene!r}: matched {len(base_hits)} genes "
                f"(indices {base_hits[:5]}) in PBX gene/id"
            )
        raise KeyError(f"Gene {gene!r} not found in PBX gene/name or gene/id ({self.n_genes} genes)")

    def resolve_cell_mask(self, cell_mask: Any) -> np.ndarray:
        """Resolve a bool mask, integer indices, packed bit bytes, or pbx-manifest/v1 cell_mask dict."""
        return _resolve_cell_mask(self.n_cells, cell_mask)

    @property
    def is_proteomics(self) -> bool:
        return str(self.meta.get("modality", "")).strip().lower() == "proteomics"

    def read_gene_counts(self, gene: str | int, *, missing_as_nan: bool | None = None) -> np.ndarray:
        """Read one gene/protein's dense float64 vector across all `n_cells` in O(1) single-shard I/O.

        For proteomics `.pbx` files (`meta['modality'] == 'proteomics'`), unstored sparse entries
        represent unobserved MS intensities and default to `NaN` (`missing_as_nan=True`) unless
        explicitly overridden. For count modalities (RNA/ATAC/spatial), unstored entries are `0.0`.
        """
        idx, _, _ = self.resolve_gene(gene)
        use_nan = self.is_proteomics if missing_as_nan is None else bool(missing_as_nan)
        out = np.full(self.n_cells, np.nan, dtype=np.float64) if use_nan else np.zeros(self.n_cells, dtype=np.float64)
        c = self.directory.get("counts")
        if not c or "genes" not in c:
            if c and "cells" in c:
                mat = self.read_counts_csr().tocsc()
                s0, s1 = int(mat.indptr[idx]), int(mat.indptr[idx + 1])
                if s1 > s0:
                    out[mat.indices[s0:s1].astype(np.int64)] = mat.data[s0:s1].astype(np.float64)
            return out
        t = c["genes"]
        starts, width, codec = _validate_shard_table(t, self.n_genes, self.n_cells, "genes")
        shard_i = bisect.bisect_right(starts, idx) - 1
        if shard_i < 0 or shard_i >= len(starts) - 1:
            raise PbxError(f"Gene index {idx} not covered by gene shard starts")
        a, b = starts[shard_i], starts[shard_i + 1]
        packed = self._fetch(self.data_offset + int(t["offset"][shard_i]), int(t["size"][shard_i]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][shard_i]):
            raise PbxError(f"CRC-32 mismatch on gene shard {shard_i}")
        raw = _decompress(packed, codec, int(t["raw"][shard_i]))
        sizes, cell_idx, vals = _decode_shard(
            raw, b - a, int(t["values"][shard_i]), width, self._lut, max_index=self.n_cells,
        )
        rel = idx - a
        s0 = int(np.sum(sizes[:rel], dtype=np.int64))
        s1 = s0 + int(sizes[rel])
        if s1 > s0:
            out[cell_idx[s0:s1].astype(np.int64)] = vals[s0:s1].astype(np.float64)
        return out


    def gene_svg(self) -> dict[str, Any] | None:
        """Return spatial variable-gene `qval` & category labels mapped via `gene/svg` categories."""
        if "gene/svg" not in self.blocks:
            return None
        b = self.blocks["gene/svg"]
        svg = self._read_block("gene/svg")
        cat = svg["category"]
        cats = b.get("categories")
        if cats is not None:
            cats_a = np.asarray(cats, dtype=object)
            codes = np.asarray(cat, dtype=np.int64)
            if codes.size > 0 and (int(codes.min()) < 0 or int(codes.max()) >= cats_a.size):
                raise PbxError(f"Out-of-bounds category code in block 'gene/svg' (categories={cats_a.size})")
            cat = cats_a[codes]
        return {"qval": svg["qval"], "category": cat}

    def total_counts_per_cell(self) -> np.ndarray | None:
        for col in ("total_counts", "n_umis"):
            if f"cell/{col}" in self.blocks:
                return np.asarray(self.cell_column(col), dtype=np.float64).ravel()
        return None

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts, width, codec = _validate_shard_table(t, self.n_cells, self.n_genes, "cells")
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut, max_index=self.n_genes)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        from scipy import sparse

        if self._panbiota is not None and not force_gene_fallback:
            for attr in ("to_csr", "counts_csr"):
                if hasattr(self._panbiota, attr):
                    try:
                        return getattr(self._panbiota, attr)()
                    except Exception:
                        pass

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and isinstance(t_cells, dict)
            and "codec" in t_cells
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _validate_shard_table(t_cells, self.n_cells, self.n_genes, "cells")
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            indptr = np.zeros(self.n_cells + 1, dtype=np.int64)
            indices = np.zeros(total_nnz, dtype=np.int32)
            data = np.zeros(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                if pos + nnz > total_nnz:
                    raise PbxError(f"Cell chunk nnz overflow: {pos + nnz} > {total_nnz}")
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            if pos != total_nnz or indptr[0] != 0 or indptr[-1] != total_nnz or not np.all(np.diff(indptr) >= 0):
                raise PbxError("Malformed CSR indptr (non-monotone or bounds mismatch)")
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        if "genes" not in c:
            raise PbxError("PBX counts missing 'genes' shard table for fallback read")
        t_genes = c["genes"]
        starts, width, codec = _validate_shard_table(t_genes, self.n_genes, self.n_cells, "genes")
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        g_indptr = np.zeros(self.n_genes + 1, dtype=np.int64)
        g_indices = np.zeros(total_nnz, dtype=np.int32)
        g_data = np.zeros(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut, max_index=self.n_cells)
            nnz = vals.size
            if pos + nnz > total_nnz:
                raise PbxError(f"Gene shard nnz overflow: {pos + nnz} > {total_nnz}")
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        if pos != total_nnz or g_indptr[0] != 0 or g_indptr[-1] != total_nnz or not np.all(np.diff(g_indptr) >= 0):
            raise PbxError("Malformed CSC gene-shard indptr (non-monotone or bounds mismatch)")
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()


def _blom_rank_int(y: np.ndarray) -> np.ndarray:
    """Blom rank inverse-normal transformation (tie-averaged, exact sample-permutation equivariant)."""
    from scipy.special import ndtri

    arr = np.asarray(y, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return arr.copy()
    order = np.argsort(arr, kind="mergesort")
    s_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_vals[j] == s_vals[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return np.asarray(ndtri((ranks - 0.375) / (n + 0.25)), dtype=np.float64)


def _resolve_cell_mask(n_cells: int, cell_mask: Any) -> np.ndarray:
    """Resolve optional `cell_mask` (bool array, int indices, packed bit bytes, or pbx-manifest/v1 dict) to bool[n_cells]."""
    if cell_mask is None:
        return np.ones(n_cells, dtype=bool)
    if isinstance(cell_mask, dict):
        if "uri" in cell_mask:
            uri = str(cell_mask["uri"])
            off = int(cell_mask.get("offset", 0))
            if off < 0:
                raise PbxError(f"Negative cell_mask offset {off}")
            n_bytes = (n_cells + 7) // 8
            if uri.lower().startswith(("http://", "https://")):
                raw = _HttpRangeSource(uri).read(off, n_bytes)
            else:
                with open(uri, "rb") as fh:
                    fh.seek(off)
                    raw = fh.read(n_bytes)
        elif "bytes" in cell_mask:
            raw = bytes(cell_mask["bytes"])
        else:
            raise ValueError("cell_mask dict must contain 'uri' or 'bytes'")
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
        if bits.size < n_cells:
            raise PbxError(f"cell_mask bitlength {bits.size} < n_cells {n_cells}")
        mask = bits[:n_cells].astype(bool)
        if "kept" in cell_mask and int(mask.sum()) != int(cell_mask["kept"]):
            raise PbxError(f"cell_mask kept count {int(mask.sum())} != manifest kept {int(cell_mask['kept'])}")
        return mask
    if isinstance(cell_mask, (bytes, bytearray, memoryview)):
        bits = np.unpackbits(np.frombuffer(cell_mask, dtype=np.uint8), bitorder="big")
        if bits.size < n_cells:
            raise PbxError(f"cell_mask bitlength {bits.size} < n_cells {n_cells}")
        return bits[:n_cells].astype(bool)
    arr = np.asarray(cell_mask)
    if arr.dtype == bool:
        if arr.ndim != 1 or arr.size != n_cells:
            raise ValueError(f"Boolean cell_mask must have shape ({n_cells},), got {arr.shape}")
        return arr.copy()
    if np.issubdtype(arr.dtype, np.integer):
        idx = arr.ravel().astype(np.int64)
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= n_cells):
            raise ValueError(f"Integer cell_mask indices out of [0, {n_cells})")
        mask = np.zeros(n_cells, dtype=bool)
        mask[idx] = True
        return mask
    raise TypeError(f"Unsupported cell_mask type {type(cell_mask).__name__} / dtype {arr.dtype}")


def pbx_summary(source: str | os.PathLike[str] | PbxReader) -> dict[str, Any]:
    """Return fast front-only metadata summary of a `.pbx` file or URL."""
    own = not isinstance(source, PbxReader)
    reader = PbxReader(source) if own else source
    try:
        gnames = reader.gene_names()
        gids = reader.gene_ids()
        return {
            "path": reader.path,
            "n_cells": int(reader.n_cells),
            "n_genes": int(reader.n_genes),
            "nnz": int(reader.nnz),
            "flags": int(reader.flags),
            "cell_columns": list(reader.cell_columns),
            "meta": dict(reader.meta),
            "sample_gene_names": gnames[:10],
            "sample_gene_ids": gids[:10],
                    "coordinates": dict(reader.meta["coordinates"]) if isinstance(reader.meta.get("coordinates"), dict) else None,
        }
    finally:
        if own:
            reader.close()



_RECOGNIZED_DONOR_COLS = (
    "donor", "donor_id", "sample", "sample_id", "individual", "individual_id",
    "patient", "patient_id", "subject", "subject_id", "mouse", "mouse_id",
    "animal", "animal_id", "biosample", "biosample_id", "participant", "participant_id", "case", "case_id",
)


def validate_pbx_genotype_alignment(
    path: str | os.PathLike[str],
    *,
    donor_col: str | None,
    sample_ids: Any = None,
    cell_type_col: str | None = None,
    cell_type: str | Sequence[str] | None = None,
    cell_mask: Any = None,
) -> None:
    """Guard against silent donor-row scrambling and cell-level genotype pseudoreplication."""
    if sample_ids is not None:
        s_list = [str(x) for x in sample_ids]
        if len(s_list) != len(set(s_list)):
            seen: set[str] = set()
            dups = [x for x in s_list if x in seen or seen.add(x)]
            raise ValueError(
                f"sample_ids contains duplicate entries (e.g. {dups[:5]}); "
                "each row of X must map to a unique donor/sample ID."
            )
    if donor_col is not None:
        if sample_ids is None:
            raise ValueError(
                f"sample_ids is required when passing a .pbx file with donor_col={donor_col!r} "
                "so pseudobulk rows align deterministically to the genotype matrix X (never relying on sorted donor order)."
            )
        return
    own_r = not isinstance(path, PbxReader)
    reader = PbxReader(path) if own_r else path
    try:
        avail = {c.lower(): c for c in reader.cell_columns}
        hit = next((avail[k] for k in _RECOGNIZED_DONOR_COLS if k in avail), None)
        if hit is None:
            return
        keep = np.ones(reader.n_cells, dtype=bool)
        if cell_mask is not None:
            keep &= reader.resolve_cell_mask(cell_mask)
        if cell_type is not None:
            ct_col = cell_type_col
            if ct_col is None:
                for cand in ("cell_type", "celltype", "cluster", "leiden", "annotation", "type"):
                    if cand in avail:
                        ct_col = avail[cand]
                        break
            if ct_col is not None:
                ct_vals = np.asarray([str(x) for x in reader.cell_column(ct_col)], dtype=object)
                allowed = {str(cell_type)} if isinstance(cell_type, str) else {str(x) for x in cell_type}
                keep &= np.isin(ct_vals, list(allowed))
        idx_k = np.flatnonzero(keep)
        if idx_k.size <= 1:
            return
        vals = [str(x) for x in reader.cell_column(hit)[idx_k]]
        n_uniq = len(set(vals))
        if idx_k.size > n_uniq:
            raise ValueError(
                f".pbx file contains donor column {hit!r} with repeated cells per donor "
                f"({idx_k.size} cells across {n_uniq} unique donors). Pass donor_col={hit!r} and sample_ids=... "
                "to pseudobulk and align to X instead of pseudoreplicating donor genotypes across cells."
            )
    finally:
        if own_r:
            reader.close()

def read_pbx_expression(
    source: str | os.PathLike[str] | PbxReader,
    *,
    gene: str,
    donor_col: str | None = None,
    cell_type_col: str | None = None,
    cell_type: str | Sequence[str] | None = None,
    cell_mask: Any = None,
    covariate_cols: Sequence[str] | None = None,
    donors: Sequence[str] | None = None,
    aggregate: str = "log1p_cpm",
    rank_int: bool = False,
) -> dict[str, Any]:
    """Extract a donor-pseudobulk (or cell-level) expression vector `y` and numeric covariates `C` from a `.pbx` file.

    Uses O(1) single-gene shard extraction (`codec=2` deflate-raw, pure stdlib `zlib`) so reading one gene
    from a 50k-cell `.pbx` takes < 1 ms without unpacking the full count matrix.
    """
    if aggregate not in ("log1p_cpm", "sum", "mean", "mean_log1p_cp10k"):
        raise ValueError(f"Unsupported aggregate={aggregate!r}; choose 'log1p_cpm', 'sum', 'mean', or 'mean_log1p_cp10k'")
    own = not isinstance(source, PbxReader)
    reader = PbxReader(source) if own else source
    try:
        if not isinstance(gene, str) or not gene:
            raise TypeError(f"gene must be a non-empty gene name or gene_id string (never a column index), got {type(gene).__name__}")
        gene_idx, gene_name, gene_id = reader.resolve_gene(gene)
        is_prot = reader.is_proteomics
        counts = reader.read_gene_counts(gene_idx, missing_as_nan=is_prot)
        n_cells = counts.size
        mask = _resolve_cell_mask(n_cells, cell_mask)

        if cell_type is not None:
            ct_col = cell_type_col
            if ct_col is None:
                for cand in ("cell_type", "cluster"):
                    if cand in reader.cell_columns:
                        ct_col = cand
                        break
            if ct_col is None:
                raise ValueError("cell_type was requested but no cell_type_col was provided or found in PBX")
            ct_vals = np.asarray([str(x) for x in reader.cell_column(ct_col)], dtype=object)
            allowed = {str(cell_type)} if isinstance(cell_type, str) else {str(x) for x in cell_type}
            mask &= np.isin(ct_vals, list(allowed))
            if not np.any(mask):
                raise ValueError(f"No cells matched cell_type={cell_type!r} in cell/{ct_col}")

        idx_keep = np.flatnonzero(mask)
        c_keep = counts[idx_keep]
        tot_all = reader.total_counts_per_cell()
        tot_keep = None if tot_all is None else np.maximum(tot_all[idx_keep], 0.0)

        # Resolve sample grouping (donor pseudobulk vs cell-level)
        if donor_col is not None:
            d_raw = np.asarray([str(x) for x in reader.cell_column(donor_col)], dtype=object)[idx_keep]
            if donors is not None:
                sample_ids = [str(x) for x in donors]
                if len(sample_ids) != len(set(sample_ids)):
                    seen_d: set[str] = set()
                    dups_d = [x for x in sample_ids if x in seen_d or seen_d.add(x)]
                    raise ValueError(f"Duplicate entries in donors/sample_ids are not allowed: {dups_d[:5]}")
                present = set(d_raw.tolist())
                missing = [d for d in sample_ids if d not in present]
                if missing:
                    raise ValueError(f"Requested donor(s) not present after filtering: {missing[:5]}")
            else:
                sample_ids = sorted(set(d_raw.tolist()))
            group_members: list[np.ndarray] = [np.flatnonzero(d_raw == d) for d in sample_ids]
        else:
            all_bcs = reader.barcodes()
            bcs = [all_bcs[i] for i in idx_keep.tolist()]
            if donors is not None:
                bc_map = {b: i for i, b in enumerate(bcs)}
                sample_ids = [str(x) for x in donors]
                if len(sample_ids) != len(set(sample_ids)):
                    seen_b: set[str] = set()
                    dups_b = [x for x in sample_ids if x in seen_b or seen_b.add(x)]
                    raise ValueError(f"donors/sample_ids contains duplicate entries (e.g. {dups_b[:5]})")
                missing = [b for b in sample_ids if b not in bc_map]
                if missing:
                    raise ValueError(f"Requested barcode(s) not present after filtering: {missing[:5]}")
                group_members = [np.array([bc_map[b]], dtype=np.int64) for b in sample_ids]
            else:
                sample_ids = bcs
                group_members = [np.array([i], dtype=np.int64) for i in range(len(bcs))]

        n_samp = len(sample_ids)
        n_cells_per = np.array([len(g) for g in group_members], dtype=np.int64)
        all_bcs = reader.barcodes()
        kept_bcs = [all_bcs[i] for i in idx_keep.tolist()]
        numis_all = np.asarray(reader.cell_column("n_umis"), dtype=np.float64).ravel() if "n_umis" in reader.cell_columns else None
        numis_keep = None if numis_all is None else numis_all[idx_keep]
        n_umis_samp = np.array(
            [math.fsum(sorted(numis_keep[grp].tolist())) for grp in group_members],
            dtype=np.float64,
        ) if numis_keep is not None else None

        y = np.empty(n_samp, dtype=np.float64)
        for i, grp in enumerate(group_members):
            vals_g = c_keep[grp]
            if is_prot:
                fin = vals_g[np.isfinite(vals_g)]
                if fin.size == 0:
                    y[i] = math.nan
                elif aggregate == "sum":
                    y[i] = math.fsum(sorted(fin.tolist()))
                else:
                    # Proteomics .pbx stores native/plex-centered MS intensities (may be <= -1.0);
                    # default "log1p_cpm" and "mean" aggregate directly as finite mean on native scale.
                    y[i] = math.fsum(sorted(fin.tolist())) / float(fin.size)
            elif aggregate == "sum":
                y[i] = math.fsum(sorted(vals_g.tolist()))
            elif aggregate == "mean":
                y[i] = math.fsum(sorted(vals_g.tolist())) / float(len(grp))
            elif aggregate == "mean_log1p_cp10k":
                if tot_keep is not None:
                    denom = np.maximum(tot_keep[grp], 1.0)
                    lvals = np.log1p(1e4 * vals_g / denom)
                else:
                    lvals = np.log1p(vals_g)
                y[i] = math.fsum(sorted(lvals.tolist())) / float(len(grp))
            else:  # log1p_cpm
                s_cnt = math.fsum(sorted(vals_g.tolist()))
                if tot_keep is not None:
                    s_tot = math.fsum(sorted(tot_keep[grp].tolist()))
                    y[i] = math.log1p(1e6 * s_cnt / max(s_tot, 1.0))
                else:
                    y[i] = math.log1p(s_cnt / max(float(len(grp)), 1.0))

        if rank_int:
            fin_m = np.isfinite(y)
            if np.all(fin_m):
                y = _blom_rank_int(y)
            elif np.any(fin_m):
                y_out = np.full_like(y, np.nan)
                y_out[fin_m] = _blom_rank_int(y[fin_m])
                y = y_out

        # Deterministic numeric + one-hot categorical covariate matrix (zero NaN leakage!)
        cov_cols_out: list[np.ndarray] = []
        cov_names_out: list[str] = []
        if covariate_cols:
            for cname in covariate_cols:
                raw_col = reader.cell_column(cname)
                arr_col = np.asarray(raw_col)
                if arr_col.ndim == 2:
                    sub2 = arr_col[idx_keep].astype(np.float64)
                    for d_j in range(sub2.shape[1]):
                        v_out = np.empty(n_samp, dtype=np.float64)
                        for i, grp in enumerate(group_members):
                            gvals = sub2[grp, d_j]
                            fin = gvals[np.isfinite(gvals)]
                            v_out[i] = math.fsum(sorted(fin.tolist())) / float(fin.size) if fin.size else 0.0
                        if not np.all(np.isfinite(v_out)):
                            raise ValueError(f"Non-finite values in covariate {cname}[{d_j}]")
                        cov_cols_out.append(v_out)
                        cov_names_out.append(f"{cname}_{d_j}")
                elif arr_col.dtype.kind in ("f", "i", "u"):
                    sub1 = arr_col[idx_keep].astype(np.float64)
                    v_out = np.empty(n_samp, dtype=np.float64)
                    for i, grp in enumerate(group_members):
                        gvals = sub1[grp]
                        fin = gvals[np.isfinite(gvals)]
                        v_out[i] = math.fsum(sorted(fin.tolist())) / float(fin.size) if fin.size else 0.0
                    cov_cols_out.append(v_out)
                    cov_names_out.append(str(cname))
                else:
                    # Categorical column -> deterministic sorted categories, drop-first (full column rank), sample-level proportions!
                    s_col = np.asarray([str(x) for x in raw_col], dtype=object)[idx_keep]
                    used_cells = np.concatenate(group_members) if group_members else np.empty(0, dtype=np.int64)
                    cats = sorted(set(s_col[used_cells].tolist())) if used_cells.size else []
                    for cat in cats[1:]:
                        v_out = np.empty(n_samp, dtype=np.float64)
                        for i, grp in enumerate(group_members):
                            v_out[i] = float(np.mean(s_col[grp] == cat))
                        cov_cols_out.append(v_out)
                        cov_names_out.append(f"{cname}={cat}")

        cov_mat = np.column_stack(cov_cols_out) if cov_cols_out else None
        if cov_mat is not None and not np.all(np.isfinite(cov_mat)):
            raise ValueError("Constructed PBX covariate matrix contains non-finite values")

        return {
            "y": y,
            "donors": sample_ids,
            "barcodes": kept_bcs if donor_col is None else None,
            "n_umis": n_umis_samp,
            "gene_name": gene_name,
            "gene_id": gene_id,
            "gene_index": int(gene_idx),
            "covariates": cov_mat,
            "covariate_names": cov_names_out,
            "n_cells_per_sample": n_cells_per,
            "meta": dict(reader.meta),
        }
    finally:
        if own:
            reader.close()


def write_pbx_v1(
    path: str | os.PathLike[str],
    counts_cg: np.ndarray,
    *,
    gene_names: Sequence[str],
    gene_ids: Sequence[str] | None = None,
    barcodes: Sequence[str] | None = None,
    cell_columns: dict[str, np.ndarray | Sequence[Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a valid, CRC-32-verified PBX1 v1 file (pure stdlib `zlib` deflate-raw, zero external deps)."""
    mat = np.asarray(counts_cg, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError("counts_cg must be 2D (n_cells, n_genes)")
    n_cells, n_genes = mat.shape
    if len(gene_names) != n_genes:
        raise ValueError("len(gene_names) must match n_genes")
    if gene_ids is not None and len(gene_ids) != n_genes:
        raise ValueError("len(gene_ids) must match n_genes")
    if barcodes is None:
        barcodes = [f"CELL_{i:06d}" for i in range(n_cells)]

    def _deflate_raw(raw: bytes) -> bytes:
        co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
        return co.compress(raw) + co.flush()

    def _pad8(buf: bytearray) -> None:
        rem = len(buf) & 7
        if rem:
            buf.extend(b"\x00" * (8 - rem))

    data_buf = bytearray()
    blocks: list[dict[str, Any]] = []

    def _add_block(name: str, btype: str, arrays_spec: list[tuple[str, str, list[int], bytes, str | None]], extra: dict[str, Any] | None = None) -> None:
        _pad8(data_buf)
        off = len(data_buf)
        raw_parts = bytearray()
        arr_meta = []
        for aname, dtype, shape, payload, flt in arrays_spec:
            at = len(raw_parts)
            raw_parts.extend(payload)
            ent: dict[str, Any] = {"name": aname, "dtype": dtype, "shape": shape, "at": at, "bytes": len(payload)}
            if flt:
                ent["filter"] = flt
            arr_meta.append(ent)
        packed = _deflate_raw(bytes(raw_parts))
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        data_buf.extend(packed)
        blk: dict[str, Any] = {
            "name": name, "type": btype, "codec": CODEC_DEFLATE,
            "offset": off, "size": len(packed), "raw": len(raw_parts), "crc": crc,
            "arrays": arr_meta,
        }
        if extra:
            blk.update(extra)
        blocks.append(blk)

    # Cell blocks
    bc_bytes = "\n".join(str(x) for x in barcodes).encode("utf-8")
    _add_block("cell/barcode", "meta", [("barcode", "utf8", [n_cells], bc_bytes, None)])
    tot = np.sum(mat, axis=1, dtype=np.float32)
    _add_block("cell/total_counts", "meta", [("total_counts", "f32", [n_cells], _shuffle(tot), "shuffle")])

    if cell_columns:
        for col, vals in cell_columns.items():
            arr = np.asarray(vals)
            if arr.shape[0] != n_cells:
                raise ValueError(f"cell/{col} length {arr.shape[0]} != n_cells {n_cells}")
            if arr.dtype.kind in ("f", "i", "u"):
                if arr.dtype.kind == "f":
                    a_s = arr.astype("<f4")
                    dt_s = "f32"
                else:
                    a_s = arr.astype("<i4")
                    dt_s = "i32"
                _add_block(f"cell/{col}", "meta", [(col, dt_s, list(a_s.shape), _shuffle(a_s), "shuffle")])
            else:
                s_vals = [str(x) for x in arr.tolist()]
                cats = sorted(set(s_vals))
                c_idx = {c: i for i, c in enumerate(cats)}
                codes = np.array([c_idx[s] for s in s_vals], dtype="<u2" if len(cats) > 255 else "|u1")
                dt_s = "u16" if len(cats) > 255 else "u8"
                _add_block(f"cell/{col}", "meta", [(col, dt_s, [n_cells], _shuffle(codes), "shuffle" if dt_s == "u16" else None)], extra={"categories": cats})

    # Gene blocks
    _add_block("gene/name", "meta", [("name", "utf8", [n_genes], "\n".join(str(x) for x in gene_names).encode("utf-8"), None)])
    if gene_ids is not None and list(gene_ids) != list(gene_names):
        _add_block("gene/id", "meta", [("id", "utf8", [n_genes], "\n".join(str(x) for x in gene_ids).encode("utf-8"), None)])

    front_end_rel = len(data_buf)

    # Dictionary of up to 255 commonest nonzero float32 values
    nz_vals = mat[mat != 0.0]
    if nz_vals.size > 0:
        uniq, cnts = np.unique(nz_vals, return_counts=True)
        top_ord = np.argsort(-cnts)[:255]
        lut_vals = uniq[top_ord].astype("<f4")
    else:
        lut_vals = np.zeros(0, dtype="<f4")
    lut_map = {float(v): i for i, v in enumerate(lut_vals.tolist())}

    def _pack_shards(M: np.ndarray, max_rows: int, idx_width: int) -> dict[str, Any]:
        n_rows = M.shape[0]
        dt_i = np.dtype("<u2") if idx_width == 2 else np.dtype("<u4")
        starts, offs, szs, raws, vcnts, crcs = [0], [], [], [], [], []
        r0 = 0
        while r0 < n_rows:
            r1 = min(n_rows, r0 + max_rows)
            sizes = np.empty(r1 - r0, dtype="<u4")
            idx_list, val_list = [], []
            for ri in range(r0, r1):
                nz = np.flatnonzero(M[ri] != 0.0)
                sizes[ri - r0] = nz.size
                if nz.size:
                    idx_list.append(nz.astype(dt_i))
                    val_list.append(M[ri, nz].astype("<f4"))
            if idx_list:
                all_idx = np.concatenate(idx_list)
                all_val = np.concatenate(val_list)
            else:
                all_idx = np.zeros(0, dtype=dt_i)
                all_val = np.zeros(0, dtype="<f4")
            gaps = np.empty_like(all_idx)
            if all_idx.size:
                gaps[0] = all_idx[0]
                gaps[1:] = all_idx[1:] - all_idx[:-1]
            codes = np.empty(all_val.size, dtype=np.uint8)
            escapes = []
            for k, fv in enumerate(all_val.tolist()):
                c_id = lut_map.get(fv, ESCAPE)
                codes[k] = c_id
                if c_id == ESCAPE:
                    escapes.append(fv)
            esc_arr = np.array(escapes, dtype="<f4")
            raw_sh = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + _shuffle(esc_arr)
            packed = _deflate_raw(raw_sh)
            _pad8(data_buf)
            offs.append(len(data_buf))
            szs.append(len(packed))
            raws.append(len(raw_sh))
            vcnts.append(int(all_val.size))
            crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
            data_buf.extend(packed)
            starts.append(r1)
            r0 = r1
        return {
            "codec": CODEC_DEFLATE, "index_width": idx_width,
            "start": starts, "offset": offs, "size": szs, "raw": raws, "values": vcnts, "crc": crcs,
        }

    g_width = 2 if n_cells <= 65536 else 4
    c_width = 2 if n_genes <= 65536 else 4
    gene_shards = _pack_shards(mat.T, max_rows=64, idx_width=g_width)
    cell_chunks = _pack_shards(mat, max_rows=2048, idx_width=c_width)

    directory = {
        "format": "pbx", "version": 1,
        "meta": dict(meta or {"modality": "rna", "matrix": "molecule counts"}),
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(lut_vals.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": gene_shards,
            "cells": cell_chunks,
        },
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = ((dir_offset + len(dir_packed) + 7) // 8) * 8
    pad_between = data_offset - (dir_offset + len(dir_packed))
    file_length = data_offset + len(data_buf)
    front_length = data_offset + front_end_rel

    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    header = hdr_wo_crc + struct.pack("<I", hdr_crc)

    out_path = Path(path)
    out_path.write_bytes(header + dir_packed + (b"\x00" * pad_between) + bytes(data_buf))
    return out_path
