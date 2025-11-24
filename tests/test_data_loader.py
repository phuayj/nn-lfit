import numpy as np

from tools.data_loader import load_bench


def test_load_bench_parses_boolean_st_file(tmp_path, monkeypatch):
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    bench_file = bench_dir / "tiny.st"

    # Minimal valid .st structure for two boolean variables.
    bench_file.write_text(
        "\n".join(
            [
                "VAR_NAMES a b",
                "VAR a 0 1",
                "VAR b 0 1",
                " a=0 b=0 : a=0 b=1",
                " a=0 b=1 : a=1 b=0",
            ]
        )
        + "\n",
        encoding="ascii",
    )

    # Loader expects to run relative to repo root; switch into the tmp fixture.
    monkeypatch.chdir(tmp_path)

    data = load_bench("tiny")

    assert data["inlabels"] == ["a", "b"]
    assert data["outlabels"] == ["a", "b"]
    assert data["type"] == "bool"
    # Two transitions, two variables.
    np.testing.assert_array_equal(data["inputs"], np.array([[0, 0], [0, 1]]))
    np.testing.assert_array_equal(data["outputs"], np.array([[0, 1], [1, 0]]))
