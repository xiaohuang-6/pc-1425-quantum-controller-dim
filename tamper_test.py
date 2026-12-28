#!/usr/bin/env python3
"""Run 28 real math, code, audit, and manifest tamper tests on PC-1425."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent


def make_copy(tmp: Path) -> Path:
    dst = tmp / "repo"
    shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    return dst


def edit_json(path: Path, fn) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_verify(dst: Path, mode: str) -> tuple[int, str]:
    if mode == "full":
        r = subprocess.run([sys.executable, "-B", str(dst / "verify.py")],
                           capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr)
    # Math-only check (bypasses manifest + C++ live recompile so mutant JSON is tested directly!)
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(dst)!r}); import verify as V; "
        f"r=Path({str(dst)!r}); "
        "c=json.loads((r/'data/certificates.json').read_text()); "
        "p=json.loads((r/'data/cpp_results.json').read_text()); "
        "V.run_verification(c, p, check_manifest_flag=False, run_cpp_live=False, repo=r)"
    )
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)


def main() -> None:
    tests = [
        # Manifest / integrity tampers (full verify.py)
        ("manifest_corrupt_sha", "full", lambda d: edit_json(d / "manifest.json", lambda j: j["files"]["proof.md"].__setitem__("sha256", "0" * 64))),
        ("manifest_corrupt_bytes", "full", lambda d: edit_json(d / "manifest.json", lambda j: j["files"]["README.md"].__setitem__("bytes", 1))),
        ("manifest_missing_file", "full", lambda d: (d / "sources.md").unlink()),
        ("manifest_extra_rogue_file", "full", lambda d: (d / "rogue.txt").write_text("tamper")),
        ("manifest_wrong_problem", "full", lambda d: edit_json(d / "manifest.json", lambda j: j.__setitem__("problem", "PC-999999"))),
        ("proof_single_byte_flip", "full", lambda d: (d / "proof.md").write_text((d / "proof.md").read_text() + " ")),
        ("cpp_source_tampered", "full", lambda d: (d / "cpp/controller_dim_solver.cpp").write_text((d / "cpp/controller_dim_solver.cpp").read_text().replace("4.0", "5.0", 1))),
        # Math / certificate / C++ numerical tampers (math-only path)
        ("t1_tau2_coeff_flipped", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem1_backaction"]["impedance_sweep"][0].__setitem__("tau2_DG_coeff_over_varF", 3.5))),
        ("t1_purity_rate_wrong", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem1_backaction"]["impedance_sweep"][1].__setitem__("purity_decay_rate", 0.0))),
        ("t1_sidon_fake_var_zero", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem1_backaction"]["sidon_compression"][0].__setitem__("min_var_F", 0.0))),
        ("t1_hc_flag_false", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem1"]["pure_coherent_qubit"].__setitem__("hc_plus_GFC_zero", False))),
        ("t2_filtration_dim_drop", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem2"]["exact_shift_filtration_checks"][0].__setitem__("exact_dimension_lower_bound", 3))),
        ("t2_dirichlet_lo_shifted", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem2"]["dirichlet_sidelobes_80dps"][0]["max_sidelobe_iv"].__setitem__("lo", "0.999999"))),
        ("t2_trigger_zero_eps", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem2_threshold"]["approx_unitary_trigger"][0].__setitem__("eps_min_unitary_opt", 0.0))),
        ("t3_heisenberg_flag_false", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem3"].__setitem__("return_port_x_backaction_zero", False))),
        ("t3_poisson_cutoff_too_small", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem3"]["poisson_vs_weyl_heuristic_80dps"][0].__setitem__("d_fock_poisson_2tail_1e4", 5))),
        ("t3_dvr_gain_broken", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem3_homodyne_linear"]["qnd_branch_nbar16"][-1].__setitem__("dvr_dx", 1.0))),
        ("t4_lambda_c_wrong", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem4"].__setitem__("critical_Lambda_c", "1/2"))),
        ("t4_wonham_arb_corrupted", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem4"]["mse_table_80dps"][0]["V_Wonham_arb80"].__setitem__("mid", "0.5"))),
        ("t4_dolinar_wrong", "math", lambda d: edit_json(d / "data/cpp_results.json", lambda j: j["theorem4_wonham"][2].__setitem__("V_dolinar_d2", 0.05))),
        ("t5_bernstein_rho_wrong", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem5"]["uniform_bernstein_on_reachable_interval"][0]["rho_star_iv"].__setitem__("lo", "2.0"))),
        ("audit_flag_flipped", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["primary_source_audit"]["checked_by_calculation"][0].__setitem__("discrepancy_flagged", False))),
        # Revision-1 tamper tests
        ("t1_unit_pulse_var0_corrupted", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem1"]["sidon_unit_pulse_M7"].__setitem__("var_at_j0", "1/14"))),
        ("t2_isolated_ret_real_corrupted", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem2"]["isolated_return_port_channel_check"].__setitem__("o2_01_real_part", "0"))),
        ("t3_momentum_diffusion_flag_false", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem3"].__setitem__("return_port_dp2_diffusion_exact", False))),
        ("t5_cptp_bound_flag_false", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem5"]["cptp_completion_T8_check"][0].__setitem__("bounds_satisfied", False))),
        # Revision-2 tamper tests
        ("t5_hmm_2state_match_false", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem5"]["exact_2state_hmm_record_generator_check"].__setitem__("all_256_words_exact_match", False))),
        ("t5_clamping_bound_corrupted", "math", lambda d: edit_json(d / "data/certificates.json", lambda j: j["theorem5"]["separately_tp_clamping_controller_check"][1].__setitem__("one_minus_w_d_minus_1_exact", "1/2"))),
    ]

    rejected = 0
    for name, mode, mutate in tests:
        with tempfile.TemporaryDirectory(prefix=f"pc1425_t_{name}_") as td:
            dst = make_copy(Path(td))
            mutate(dst)
            rc, _ = run_verify(dst, mode)
            if rc != 0:
                rejected += 1
                print(f"  [REJECTED] {name}")
            else:
                print(f"  [FAIL: ACCEPTED!] {name}")
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")
    if rejected != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
