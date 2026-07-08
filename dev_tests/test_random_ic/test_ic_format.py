import os

FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'begin_dat_reference.dat')


def test_parse_header_line():
    from dynamite.random_ic import parse_ic_header
    with open(FIXTURE) as f:
        header = f.readline()
    nE, nI2, nI3 = parse_ic_header(header)
    assert nE * nI2 * nI3 == 24  # 24 data lines follow in this fixture
    assert (nE, nI2, nI3) == (2, 4, 3)


def test_parse_first_data_line_matches_known_values():
    from dynamite.random_ic import parse_ic_line
    with open(FIXTURE) as f:
        f.readline()  # skip header
        first_line = f.readline()
    parsed = parse_ic_line(first_line)
    assert parsed['iE'] == 1
    assert parsed['iI2'] == 1
    assert parsed['iI3'] == 1
    assert abs(parsed['x'] - 6.1906350331e+14) / 6.1906350331e+14 < 1e-10
    assert parsed['y'] == 0.0
    assert abs(parsed['z'] - 3.1122423983e+15) / 3.1122423983e+15 < 1e-10
    assert parsed['noreg'] == 0


def test_format_then_parse_round_trip():
    from dynamite.random_ic import parse_ic_line, format_ic_line
    with open(FIXTURE) as f:
        f.readline()
        original_line = f.readline()
    parsed = parse_ic_line(original_line)
    rewritten = format_ic_line(**parsed)
    reparsed = parse_ic_line(rewritten)
    assert parsed == reparsed


def test_full_fixture_round_trip_byte_identical():
    """Parsing every data line and reformatting it must reproduce the
    original file byte-for-byte, proving format compatibility with the
    real orbitstart output."""
    from dynamite.random_ic import parse_ic_line, format_ic_line
    with open(FIXTURE) as f:
        lines = f.readlines()
    header, data_lines = lines[0], lines[1:]
    rewritten_lines = [format_ic_line(**parse_ic_line(l)) for l in data_lines]
    for original, rewritten in zip(data_lines, rewritten_lines):
        assert original.rstrip('\n') == rewritten.rstrip('\n'), (
            f"mismatch:\n  original:  {original!r}\n  rewritten: {rewritten!r}"
        )
