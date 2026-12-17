"""Unit tests for ``orblib_settings.integrator`` validation and Fortran env wiring."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from dynamite.config_reader import _validate_orblib_integrator
from dynamite.orblib import LegacyOrbitLibrary


def test_validate_orblib_integrator_defaults_and_normalizes() -> None:
    d: dict[str, object] = {}
    assert _validate_orblib_integrator(d) == "dop853"
    assert d["integrator"] == "dop853"

    d2: dict[str, object] = {"integrator": " DPRKN8 "}
    assert _validate_orblib_integrator(d2) == "dprkn8"
    assert d2["integrator"] == "dprkn8"


def test_validate_orblib_integrator_rejects_unknown_and_non_string() -> None:
    with pytest.raises(ValueError, match="unknown integrator"):
        _validate_orblib_integrator({"integrator": "rk4"})
    with pytest.raises(TypeError, match="must be a string"):
        _validate_orblib_integrator({"integrator": 8})


def test_integrator_env_prefix_default_and_dprkn8(caplog: pytest.LogCaptureFixture) -> None:
    def _stub(method: str, is_bar: bool) -> LegacyOrbitLibrary:
        obj = LegacyOrbitLibrary.__new__(LegacyOrbitLibrary)
        obj.settings = {"integrator": method}
        obj.system = SimpleNamespace(is_bar_disk_system=lambda: is_bar)
        obj.logger = logging.getLogger("test_dprkn8_config")
        return obj

    assert _stub("dop853", False)._integrator_env_prefix() == ""
    assert _stub("dprkn8", False)._integrator_env_prefix() == "DYNAMITE_INTEGRATOR=dprkn8 "
    with caplog.at_level(logging.WARNING, logger="test_dprkn8_config"):
        pref = _stub("dprkn8", True)._integrator_env_prefix()
    assert pref == "DYNAMITE_INTEGRATOR=dprkn8 "
    assert "falls back to DOP853" in caplog.text
