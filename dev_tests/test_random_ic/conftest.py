def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (real Fortran orbit "
        "integration, deselect with '-m \"not slow\"')"
    )
