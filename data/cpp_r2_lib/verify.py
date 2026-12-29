"""Run generated code only on an isolated, disposable worker without secrets."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

CXX = shutil.which("clang++") or shutil.which("g++") or "clang++"

FLAGS = [
    CXX,
    "-std=c++20",
    "-O1",
    "-g",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-fsanitize=address,undefined",
    "-I.",
]


def verify(header, tests):
    """Return a repair hint without exposing hidden inputs, or None on success."""
    if re.search(
        r"(?m)^\s*#\s*(?:define|undef|line|error|pragma(?!\s+once\b))|"
        r"\b(?:main|exit|_Exit|quick_exit|abort|system|asm|no_sanitize)\b\s*\(?",
        header,
    ):
        return "Remove macros, suppressions, process control and main()."
    source = f"""#include "solution.hpp"
#include <cassert>
#include <string>
#include <vector>
#ifdef NDEBUG
#error Assertions required
#endif
#include <cstdio>
int main() {{
    {tests}
    std::puts("knurl-tests-complete");
}}
"""
    with TemporaryDirectory(prefix="cpp_r2_") as directory:
        root = Path(directory)
        (root / "solution.hpp").write_text(header)
        (root / "test.cpp").write_text(source)
        env = dict(
            os.environ, UBSAN_OPTIONS="halt_on_error=1", ASAN_OPTIONS="halt_on_error=1"
        )
        for cmd, timeout in [
            ([*FLAGS, "test.cpp", "-o", "check"], 45),
            (["./check"], 5),
        ]:
            try:
                with (root / "output").open("w+b") as output:
                    result = subprocess.run(
                        cmd,
                        cwd=root,
                        check=False,
                        env=env,
                        timeout=timeout,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                    output.seek(0)
                    log = output.read(8192).decode(errors="replace")
            except subprocess.TimeoutExpired:
                return "Build or execution timed out."
            if cmd[0] == "./check":
                if result.returncode or log.strip() != "knurl-tests-complete":
                    reason = re.search(
                        r"AddressSanitizer: [\w-]+|runtime error: [^\n]+", log
                    )
                    return (
                        reason[0][:250]
                        if reason
                        else "Hidden assertions failed or unexpected output."
                    )
            elif result.returncode:
                errors = [line for line in log.splitlines() if "error:" in line]
                return (
                    "Compilation failed. Check the required API. "
                    + "\n".join(errors[:4])[:1000]
                )
    return None
