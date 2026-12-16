"""PSF Gaussian deviates must not depend on how an orbit library is chunked.

``random_gauss`` draws the PSF offsets. ``integrator_integrate`` re-seeds ``ran1`` from the global
orbit index before every orbit, so an orbit's deviates must be the same whether the process
started at that orbit or integrated others first; a per-process pool or saved state breaks
this (turbo commit ab3d782). The module is compiled on its own with a small driver that
re-seeds exactly as ``integrator_integrate`` does. Needs gfortran; takes about a second.
The turbo pool version fails it (orbit 6 alone vs after orbits 1-5 differ in every deviate).
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FORTRAN = Path(__file__).resolve().parents[1] / "legacy_fortran"

DRIVER = """
program rng_driver
    use numeric_kinds
    use random_gauss_generator
    implicit none
    integer(kind=i4b) :: first, k, seed_scratch, w
    real(kind=dp) :: t(5, 2), ran1, discard
    character(len=8) :: arg
    call get_command_argument(1, arg)
    read (arg, *) first
    do k = first, 6
        ! as integrator_integrate (orblib_f_new_mirror.f90), integrator_seed = 0
        seed_scratch = -1 - mod(7919*k, 2147483646)
        discard = ran1(seed_scratch)
        do w = 1, 16
            discard = ran1(1)
        end do
        call random_gauss(t)
    end do
    print '(10es25.16)', t
end program rng_driver
"""


def _gfortran_env() -> dict[str, str]:
    """macOS gfortran links against the SDK only when SDKROOT is set."""
    env = dict(os.environ)
    if sys.platform == "darwin" and "SDKROOT" not in env and shutil.which("xcrun") is not None:
        env["SDKROOT"] = subprocess.run(
            ["xcrun", "--show-sdk-path"], check=True, capture_output=True, text=True
        ).stdout.strip()
    return env


def last_orbit_draws(module_src: str, tmp: Path, first: int) -> str:
    """Deviates of orbit 6 when the process starts at orbit ``first``."""
    (tmp / "rg.f90").write_text(module_src + DRIVER)
    exe = tmp / "rng_driver"
    if not exe.exists():
        subprocess.run(
            [
                "gfortran",
                "-O0",
                "-J",
                str(tmp),
                "-o",
                str(exe),
                str(FORTRAN / "sub" / "numeric_kinds_f.f90"),
                str(FORTRAN / "ran1_nr.f"),
                str(tmp / "rg.f90"),
            ],
            check=True,
            capture_output=True,
            env=_gfortran_env(),
        )
    return subprocess.run([str(exe), str(first)], check=True, capture_output=True, text=True).stdout


def extract_module(f90: str) -> str:
    m = re.search(
        r"^module random_gauss_generator\n.*?^end module random_gauss_generator\n", f90, re.DOTALL | re.MULTILINE
    )
    assert m is not None
    return m.group(0)


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_psf_draws_chunk_invariant(tmp_path):
    module_src = extract_module((FORTRAN / "orblib_f_new_mirror.f90").read_text())
    alone = last_orbit_draws(module_src, tmp_path, 6)
    after_others = last_orbit_draws(module_src, tmp_path, 1)
    assert alone.strip()
    assert alone == after_others
