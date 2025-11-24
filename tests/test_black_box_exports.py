import numpy as np

from nn.neural_net import NeuralNet
from nn_lfit import black_box


def test_write_dnf_file_writes_clause_header(tmp_path):
    comb = np.array([[0, 1], [1, 0]])
    fold = tmp_path / "dnf"
    black_box.write_dnf_file(comb, str(fold), "out")

    contents = (fold / "out.dnf").read_text().splitlines()
    # Header should declare vars and clauses.
    assert contents[0].strip() == "p cnf 2 2"
    # Two clauses lines follow (order doesn't matter here).
    assert len(contents) >= 3


def test_export_to_dnf_creates_expected_files(tmp_path):
    fold = tmp_path / "bench"
    fold.mkdir()

    nn = NeuralNet(
        arch=[2, 1], act_func_name="sigmoid", out_act_func_flag=True, eta=0.5, regu_name="None"
    )
    # Simple forward pass maps inputs to outputs; out_act_func_flag=True makes outputs in [0, 1].
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    outputs = np.array([[0], [1], [1], [1]], dtype=float)

    # Use i_all_mini identical to inputs since no trimming.
    black_box.export_to_dnf(
        "initialized",
        outvar_names=["y"],
        invar_names=["a", "b"],
        fold_bench=str(fold),
        i_all_mini=inputs.T,
        i_all=inputs.T,
        o_all=outputs.T,
        nn=nn,
        primer_options=None,
        verbose=False,
    )

    # Check folder structure and required files exist.
    est_file = fold / "initialized" / "est" / "y.dnf"
    ref_file = fold / "ref" / "y.dnf"
    ref_est_file = fold / "initialized" / "ref_est" / "y.dnf"
    est_nref_file = fold / "initialized" / "est_nref" / "y.dnf"
    ref_nest_file = fold / "initialized" / "ref_nest" / "y.dnf"

    for path in [est_file, ref_file, ref_est_file, est_nref_file, ref_nest_file]:
        assert path.exists(), f"Missing expected DNF file: {path}"

    # info.txt should list input variable names.
    info = (fold / "info.txt").read_text().strip()
    assert info == "var a b"


def test_generate_rules_bb_reads_info_and_dnf(tmp_path):
    fold = tmp_path / "bench"
    est_fold = fold / "step" / "est"
    ref_est_fold = fold / "step" / "ref_est"
    est_nref_fold = fold / "step" / "est_nref"
    ref_nest_fold = fold / "step" / "ref_nest"
    est_fold.mkdir(parents=True)
    ref_est_fold.mkdir(parents=True)
    est_nref_fold.mkdir(parents=True)
    ref_nest_fold.mkdir(parents=True)
    (fold / "info.txt").write_text("var x y\n", encoding="ascii")

    # Minimal DNF: 1 var, 1 clause.
    dnf_content = "p cnf 1 1\n1 0"
    (est_fold / "out.dnf").write_text(dnf_content, encoding="ascii")
    (ref_est_fold / "out.dnf").write_text(dnf_content, encoding="ascii")
    (est_nref_fold / "out.dnf").write_text(dnf_content, encoding="ascii")
    (ref_nest_fold / "out.dnf").write_text(dnf_content, encoding="ascii")

    distrib = black_box.generate_rules_bb(
        fold_bench=str(fold),
        step_names=["step"],
        outvar_names=["out"],
        colors=["g", "y", "r"],
        verbose=0,
        save_graph=False,
        primer_options=None,
    )

    # Distribution shape: steps x cases x variables
    assert np.asarray(distrib).shape == (1, 4, 1)
