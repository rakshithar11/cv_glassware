import pytest

_ROWS = []


@pytest.fixture(scope="session")
def mm_report():
    """Tests append (view, {key: error mm}, {key: reliable}); printed after the run."""
    return _ROWS


def pytest_terminal_summary(terminalreporter):
    if not _ROWS:
        return
    keys = list(_ROWS[0][1])
    tr = terminalreporter
    tr.section("ChArUco measurement errors (mm), synthetic 3-D photos; * = flagged unreliable")
    tr.write_line(f"{'view':34s}" + "".join(f"{k:>10s}" for k in keys))
    for name, err, ok in _ROWS:
        tr.write_line(f"{name:34s}" + "".join(f"{err[k]:+9.2f}{' ' if ok[k] else '*'}" for k in keys))
    for label, f in (("largest error (reliable only)", max),
                     ("mean abs. error (reliable only)", lambda v: sum(v) / len(v))):
        tr.write_line(f"{label:34s}" + "".join(
            f"{f([abs(e[k]) for _, e, ok in _ROWS if ok[k]] or [float('nan')]):9.2f} " for k in keys))
