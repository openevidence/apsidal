"""Optional portable C++20 accelerator build for apsidal (Apple Clang & GCC safe)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _compiler_supports_flag(compiler, flag: str, *, link: bool = True) -> bool:
    """Probe whether the active C++ compiler (and optionally linker) accepts a flag."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.cpp"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        try:
            objs = compiler.compile([str(src)], output_dir=td, extra_postargs=["-std=c++20", flag])
            if link:
                compiler.link_executable(objs, str(Path(td) / "probe"), extra_postargs=[flag])
            return True
        except Exception:
            return False


class OptionalCppBuildExt(build_ext):
    """Build the C++20 ctypes shared library ahead-of-time without runtime compilation."""

    def build_extensions(self) -> None:
        if os.environ.get("APSIDAL_PURE_PYTHON", "") == "1":
            return
        use_simd = _compiler_supports_flag(self.compiler, "-fopenmp-simd", link=False)  # vector loops only: no OpenMP library
        for ext in self.extensions:
            cflags = ["-std=c++20", "-O3", "-fPIC"]
            lflags: list[str] = []
            if sys.platform != "win32":
                cflags.extend(["-Wall", "-Wextra", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math"])
                cflags.append("-pthread")
                lflags.append("-pthread")
            if use_simd:
                cflags.append("-fopenmp-simd")
            if sys.platform.startswith("linux") and _compiler_supports_flag(self.compiler, "-Wl,-s", link=True):
                lflags.append("-Wl,-s")  # leave out the symbol table that only debuggers need
            if sys.platform == "darwin":  # the same on the Mac, with the names of the folders it was built in
                lflags.extend(flag for flag in ("-Wl,-S", "-Wl,-x") if _compiler_supports_flag(self.compiler, flag, link=True))
            ext.extra_compile_args = cflags
            ext.extra_link_args = lflags
        try:
            super().build_extensions()
        except Exception as exc:
            print(f"[apsidal] Optional C++20 accelerator skipped ({exc}); using NumPy reference backend.")

    def get_export_symbols(self, ext):
        return []

    def get_ext_filename(self, ext_name: str) -> str:
        parts = ext_name.split(".")
        suffix = ".dylib" if sys.platform == "darwin" else (".pyd" if sys.platform == "win32" else ".so")
        return os.path.join(*parts[:-1], f"libapsidal_core{suffix}")


ext_modules = []
if os.environ.get("APSIDAL_PURE_PYTHON", "") != "1":
    ext_modules.append(
        Extension(
            "apsidal._core",
            sources=["src/apsidal/csrc/apsidal_core.cpp", "src/apsidal/csrc/apsidal_insample.cpp"],
            depends=["src/apsidal/csrc/threads.hpp", "src/apsidal/csrc/vec.hpp"],
            language="c++",
            optional=True,
        )
    )

setup(ext_modules=ext_modules, cmdclass={"build_ext": OptionalCppBuildExt})
