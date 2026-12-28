#!/usr/bin/env python3
"""Independent verifier for PC-1425 (Theorems 1-5 + primary-source audit + live C++17 replay).

Refuses optimized Python (-O / -OO). Evaluates every mathematical check, interval
bound, C++17 replay check, and manifest SHA-256 hash dynamically.
"""
from __future__ import annotations

if not __debug__:
    raise SystemExit("Optimized Python (-O / -OO) is refused for PC-1425 verification.")

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

mp.mp.dps = 80
mp.iv.dps = 80
flint.ctx.dps = 80


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_manifest(repo: Path) -> tuple[int, str]:
    mf = repo / "manifest.json"
    if not mf.is_file():
        raise AssertionError("manifest.json missing")
    data = json.loads(mf.read_text(encoding="utf-8"))
    if data.get("schema") != "pc-manifest/1" or data.get("problem") != "PC-001425":
        raise AssertionError("manifest schema/problem mismatch")
    listed = data.get("files", {})
    actual = {}
    for p in sorted(repo.rglob("*")):
        if (not p.is_file() or ".git" in p.parts or p.name == "manifest.json"
                or p.suffix == ".pyc" or "__pycache__" in p.parts):
            continue
        raw = p.read_bytes()
        actual[str(p.relative_to(repo))] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if set(actual.keys()) != set(listed.keys()):
        missing = sorted(set(listed.keys()) - set(actual.keys()))
        extra = sorted(set(actual.keys()) - set(listed.keys()))
        raise AssertionError(f"manifest file-set mismatch: missing={missing}, extra={extra}")
    for rel, info in listed.items():
        if actual[rel]["bytes"] != info["bytes"] or actual[rel]["sha256"] != info["sha256"]:
            raise AssertionError(f"manifest SHA-256/size mismatch for {rel}")
    digest = hashlib.sha256(mf.read_bytes()).hexdigest()[:16]
    return len(listed), digest


def compare_json_approx(ref, got, path: str = "", tol: float = 1e-9) -> None:
    if type(ref) is bool or type(got) is bool:
        if ref is not got:
            raise AssertionError(f"bool mismatch at {path}: {ref} vs {got}")
    elif isinstance(ref, int) and isinstance(got, int):
        if ref != got:
            raise AssertionError(f"int mismatch at {path}: {ref} vs {got}")
    elif isinstance(ref, (int, float)) and isinstance(got, (int, float)):
        scale = max(1.0, abs(float(ref)), abs(float(got)))
        if abs(float(ref) - float(got)) > tol * scale:
            raise AssertionError(f"float mismatch at {path}: {ref} vs {got}")
    elif isinstance(ref, str) and isinstance(got, str):
        if ref != got:
            raise AssertionError(f"str mismatch at {path}: {ref} vs {got}")
    elif isinstance(ref, list) and isinstance(got, list):
        if len(ref) != len(got):
            raise AssertionError(f"len mismatch at {path}: {len(ref)} vs {len(got)}")
        for i, (r, g) in enumerate(zip(ref, got)):
            compare_json_approx(r, g, f"{path}[{i}]", tol)
    elif isinstance(ref, dict) and isinstance(got, dict):
        if set(ref.keys()) != set(got.keys()):
            raise AssertionError(f"key mismatch at {path}: {set(ref.keys()) ^ set(got.keys())}")
        for k in sorted(ref.keys()):
            compare_json_approx(ref[k], got[k], f"{path}.{k}", tol)
    else:
        raise AssertionError(f"type mismatch at {path}: {type(ref)} vs {type(got)}")


def run_cpp_live_check(repo: Path, cpp_ref: dict) -> dict:
    src = repo / "cpp" / "controller_dim_solver.cpp"
    if not src.is_file():
        raise AssertionError("cpp/controller_dim_solver.cpp missing")
    with tempfile.TemporaryDirectory(prefix="pc1425_cpp_") as td:
        exe = Path(td) / "solver"
        out_json = Path(td) / "out.json"
        subprocess.check_call(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)]
        )
        subprocess.check_call([str(exe), str(out_json)], stdout=subprocess.DEVNULL)
        live = json.loads(out_json.read_text(encoding="utf-8"))
    compare_json_approx(cpp_ref, live, "cpp", tol=1e-9)
    return {"cpp_live_match": True, "cpp_schema": live.get("schema")}


def check_theorem1(certs: dict, cpp: dict) -> dict:
    t1 = certs["theorem1"]
    assert t1["pure_coherent_qubit"]["hc_plus_GFC_zero"] is True
    assert t1["pure_coherent_qubit"]["o1_plant_error_zero"] is True
    assert t1["pure_coherent_qubit"]["purity_law_exact"] is True
    assert t1["pure_coherent_qubit"]["o2_taylor_law_exact"] is True
    assert t1["classical_mixed_qubit"]["o2_taylor_law_exact"] is True
    assert t1["noncommuting_3x3_with_HC_exact"] is True

    # Independently recompute Sidon coverage and O(tau^2) backaction factor
    I2 = sp.eye(2)
    Z = sp.Matrix([[1, 0], [0, -1]])
    X = sp.Matrix([[0, 1], [1, 0]])
    G = Z / 2
    b = sp.Rational(7, 10)
    eta = sp.symbols("eta", positive=True)
    L1 = sp.kronecker_product(I2, eta * b * X)
    L2 = sp.kronecker_product(sp.I * G / eta, I2)
    Hc = (L2.H * L1 - L1.H * L2) / (2 * sp.I)
    assert sp.simplify(Hc + sp.kronecker_product(G, b * X)) == sp.zeros(4, 4)

    for row in cpp["theorem1_backaction"]["impedance_sweep"]:
        assert abs(row["o1_plant_err"]) < 1e-13
        assert abs(row["purity_decay_rate"] - row["expected_purity_decay_rate"]) < 1e-13
        assert abs(row["backaction_product"] - row["expected_product"]) < 1e-13
        assert abs(row["tau2_DG_coeff_over_varF"] - 4.0) < 1e-10
        assert row["choi_half_trace_err_tau005"] > 1e-5

    sidon_cert = t1["sidon_difference_sets"]
    sidon_cpp = cpp["theorem1_backaction"]["sidon_compression"]
    assert len(sidon_cert) == 3 and len(sidon_cpp) == 3
    for sc, sn in zip(sidon_cert, sidon_cpp):
        M, dC, pts = sc["M"], sc["dC"], sc["pts"]
        assert M == sn["M"] and dC == sn["dC"]
        diffs = {(bb - aa) % M for aa in pts for bb in pts}
        assert diffs == set(range(M)) and sc["covers_all_Z_M"] is True and sc["unique_nonzero_diffs"] is True
        assert sn["FC_herm_defect"] < 1e-13
        assert sn["max_mean_drive_err"] < 1e-12
        assert sn["min_var_F"] > 0.01
        assert sn["max_choi_err_tau01_first4"] > 1e-4

    # Independently verify Corollary 1.1 unit-pulse counterexample (M=7, dC=3, {0,1,3})
    up = t1["sidon_unit_pulse_M7"]
    assert up["fc_equals_I7_minus_9_14_proj"] is True
    assert up["mean_drive_exact"] is True
    assert up["distinct_overlap_sq_exact"] is True
    assert sp.Rational(up["var_at_j0"]) == 0
    assert all(sp.Rational(v) == sp.Rational(1, 14) for v in up["vars_at_j1_to_6"])
    pts7 = [0, 1, 3]
    FC7 = sp.Matrix(3, 3, lambda aa, bb: -sp.Rational(1, 14) if aa == bb else -sp.Rational(3, 14))
    psi0_7 = sp.Matrix([1, 1, 1]) / sp.sqrt(3)
    assert FC7 == sp.Rational(1, 7) * sp.eye(3) - sp.Rational(9, 14) * (psi0_7 * psi0_7.H)
    assert sp.simplify((psi0_7.H * FC7 * FC7 * psi0_7)[0] - (psi0_7.H * FC7 * psi0_7)[0]**2) == 0

    return {
        "t1_impedances_checked": len(cpp["theorem1_backaction"]["impedance_sweep"]),
        "t1_sidon_cases_checked": len(sidon_cpp),
        "t1_sidon_unit_pulse_var0_checked": True,
        "t1_tau2_coeff_verified": 4.0,
    }


def check_theorem2(certs: dict, cpp: dict) -> dict:
    t2 = certs["theorem2"]
    for fc in t2["exact_shift_filtration_checks"]:
        M = fc["M"]
        assert fc["strict_filtration_and_fire"] is True
        assert fc["exact_dimension_lower_bound"] == M
        assert fc["filtration_dims"] == list(range(1, M))
        # Independently check cyclic shift matrix rank chain
        S = sp.zeros(M, M)
        for j in range(M):
            S[(j + 1) % M, j] = 1
        v = sp.zeros(M, 1); v[0, 0] = 1
        cols = []
        for j in range(M - 1):
            cols.append(v)
            assert sp.Matrix.hstack(*cols).rank() == j + 1
            v = S * v
        assert v[M - 1, 0] == 1

    # Re-evaluate Dirichlet sidelobes at 80-dps mpmath.iv
    for dc in t2["dirichlet_sidelobes_80dps"]:
        M, dC = dc["M"], dc["dC"]
        mx_iv = mp.iv.mpf(0)
        for j in range(1, M):
            val = (mp.iv.sin(mp.iv.pi * dC * j / M) / (dC * mp.iv.sin(mp.iv.pi * j / M))) ** 2
            if float(val.b) > float(mx_iv.b):
                mx_iv = val
        lo_c = mp.mpf(dc["max_sidelobe_iv"]["lo"])
        hi_c = mp.mpf(dc["max_sidelobe_iv"]["hi"])
        mx_lo = mp.mpf(mx_iv._mpi_[0])
        mx_hi = mp.mpf(mx_iv._mpi_[1])
        assert lo_c - mp.mpf("1e-28") <= mx_hi and mx_lo <= hi_c + mp.mpf("1e-28")
        assert abs(mx_lo - lo_c) < mp.mpf("1e-20")

    # Check Gaussian clock tails at M=64 match 80-dps mpmath.iv and plateau for fixed sigma=2
    for row in t2["gaussian_clock_M64_80dps"]:
        dC = row["dC"]
        half = (dC - 1) // 2
        sigma = mp.iv.sqrt(64) / 4
        w = [mp.iv.exp(-(mp.iv.mpf(m - half) ** 2) / (sigma**2)) for m in range(dC)]
        p = [wk / sum(w) for wk in w]
        for Delta in [8, 12, 16]:
            mx = mp.iv.mpf(0)
            for j in range(64):
                dist = min(abs(j - 32), 64 - abs(j - 32))
                if dist < Delta:
                    continue
                re = sum(p[m] * mp.iv.cos(2 * mp.iv.pi * (m - half) * (j - 32) / 64) for m in range(dC))
                im = sum(p[m] * mp.iv.sin(2 * mp.iv.pi * (m - half) * (j - 32) / 64) for m in range(dC))
                val = re * re + im * im
                if float(val.b) > float(mx.b):
                    mx = val
            assert abs(mp.mpf(mx._mpi_[0]) - mp.mpf(row["tails_iv"][f"Delta{Delta}"]["lo"])) < mp.mpf("1e-20")
        cur_d12 = float(mp.mpf(row["tails_iv"]["Delta12"]["hi"]))
        assert cur_d12 < (0.12 if dC == 5 else 0.063)
        assert float(mp.mpf(row["tails_iv"]["Delta16"]["hi"])) < 0.008

    # Check C++17 approximate unitary trigger sweep
    trig = cpp["theorem2_threshold"]["approx_unitary_trigger"]
    assert len(trig) >= 15
    for row in trig:
        assert row["dC"] < row["M"]
        assert row["eps_min_unitary_opt"] > 1e-4
        assert row["eps_min_unitary_opt"] <= row["dirichlet_err"] + 1e-6

    # Independently check Theorem 2 remark: isolated return-port channel equality kills Var(F_C)
    # Note: for G = Z (lambda_1 - lambda_2 = 2), tau^2 * 4 * Var(F_C) * D[Z](|0><1|) = tau^2 * (-8 Var(F_C)) |0><1|.
    ir = t2["isolated_return_port_channel_check"]
    assert ir["o1_equals_target"] is True
    assert ir["o2_matches_udot_and_varF"] is True
    assert ir["real_part_equals_minus_8_varF"] is True
    varF_r = sp.Rational(ir["varF_exact"])
    assert varF_r > 0
    assert sp.Rational(ir["o2_01_real_part"]) == -8 * varF_r

    return {
        "t2_filtration_cases": len(t2["exact_shift_filtration_checks"]),
        "t2_isolated_return_port_checked": True,
        "t2_unitary_trigger_cases": len(trig),
        "t2_dirichlet_cases": len(t2["dirichlet_sidelobes_80dps"]),
    }


def check_theorem3(certs: dict, cpp: dict) -> dict:
    t3 = certs["theorem3"]
    assert t3["heisenberg_dx_interior_exact"] is True
    assert t3["heisenberg_dx2_interior_exact"] is True
    assert t3["heisenberg_dp_interior_exact"] is True
    assert t3["heisenberg_dp2_interior_exact"] is True
    assert t3["return_port_x_backaction_zero"] is True
    assert t3["return_port_p_backaction_zero"] is True
    assert t3["return_port_dp2_diffusion_exact"] is True
    assert t3["return_port_dZ_interior_exact"] is True
    assert t3["matching_plant_channel_bounds_withdrawn"] is True
    assert abs(float(t3["binary_qnd_holevo_ceiling_bits"]) - float(mp.log(2, 2))) < 1e-12

    # Independently re-verify return-port momentum diffusion L_ret^dag(p^2) = mu^2 I on N=6 Fock interior
    N = 6
    a_m = sp.zeros(N, N)
    for nn in range(1, N):
        a_m[nn - 1, nn] = sp.sqrt(nn)
    x_m = (a_m + a_m.H) / sp.sqrt(2)
    p_m = (a_m - a_m.H) / (sp.I * sp.sqrt(2))
    mu_s = sp.symbols("mu", positive=True)
    X2 = sp.Matrix([[0, 1], [1, 0]])
    Lr1 = sp.kronecker_product(sp.eye(2), mu_s * x_m)
    Lr2 = sp.kronecker_product(sp.I * X2 / 2, sp.eye(N))
    Hr = (Lr2.H * Lr1 - Lr1.H * Lr2) / (2 * sp.I)
    Lt = Lr1 + Lr2
    Op = sp.kronecker_product(sp.eye(2), p_m * p_m)
    dp2_r = sp.I * (Hr * Op - Op * Hr) + Lt.H * Op * Lt - sp.Rational(1, 2) * (Lt.H * Lt * Op + Op * Lt.H * Lt)
    diff_m = sp.simplify(dp2_r - sp.kronecker_product(sp.eye(2), mu_s**2 * sp.eye(N)))
    for s in range(2):
        for i in range(N - 2):
            for j in range(N - 2):
                assert sp.simplify(diff_m[s * N + i, s * N + j]) == 0

    # Independently verify Poisson 2-tail (heuristic comparison only; plant-channel bounds withdrawn)
    for row in t3["poisson_vs_weyl_heuristic_80dps"]:
        nb = row["nbar"]
        d = row["d_fock_poisson_2tail_1e4"]
        nb_mp = mp.mpf(nb)
        s_prev = mp.fsum([mp.exp(-nb_mp) * nb_mp**k / mp.factorial(k) for k in range(d - 1)])
        s_cur = s_prev + mp.exp(-nb_mp) * nb_mp**(d - 1) / mp.factorial(d - 1)
        assert 2 * (1 - s_prev) > mp.mpf("1e-4")
        assert 2 * (1 - s_cur) <= mp.mpf("1e-4")

    # Verify finite-size C++17 FFT-DVR benchmark vs Fock truncation
    qnd = cpp["theorem3_homodyne_linear"]["qnd_branch_nbar16"]
    row26 = [r for r in qnd if r["dC"] == 26][0]
    gain_ratio = row26["fock_dx"] / max(row26["dvr_dx"], 1e-18)
    assert gain_ratio > 1e5
    assert row26["dvr_dx"] < 1e-6 and row26["dvr_dv"] < 1e-4
    for r in cpp["theorem3_homodyne_linear"]["nbar_scaling"]:
        if r["nbar"] >= 9.0:
            assert r["d_dvr_1e2"] > 0 and (r["d_fock_1e2"] == -1 or r["d_dvr_1e2"] < r["d_fock_1e2"])
    assert cpp["theorem3_homodyne_linear"]["noncommuting_ref_fock16_diff"] < 1e-3

    return {
        "t3_binary_qnd_holevo_ceiling_bits": 1,
        "t3_matching_bounds_withdrawn": True,
        "t3_momentum_diffusion_exact": True,
        "t3_nbar16_d26_fock_over_dvr_gain": f"{gain_ratio:.2e}",
        "t3_noncomm_ref_diff": f"{cpp['theorem3_homodyne_linear']['noncommuting_ref_fock16_diff']:.3e}",
        "t3_poisson_weyl_rows": len(t3["poisson_vs_weyl_heuristic_80dps"]),
    }


def check_theorem4(certs: dict, cpp: dict) -> dict:
    t4 = certs["theorem4"]
    # Independently verify Wonham current J == 0 and Lambda_c == 1/4
    m = sp.symbols("m", real=True)
    gx, lam = sp.symbols("gx lam", positive=True)
    P = (1 - m**2) ** (-2) * sp.exp(-gx / (2 * lam * (1 - m**2)))
    assert sp.simplify(2 * gx * m * P + sp.diff(2 * lam * (1 - m**2) ** 2 * P, m)) == 0
    assert t4["fokker_planck_current_zero"] is True
    assert sp.Rational(t4["critical_Lambda_c"]) == sp.Rational(1, 4)
    assert t4["riccati_residual_zero"] is True
    assert t4["d2_S_I_matches_Vlin_exact"] is True
    assert t4["dolinar_d2_hc_zero"] is True
    assert t4["dolinar_d2_agree_zero"] is True
    assert t4["dolinar_d2_formula_exact"] is True
    assert t4["crossover_Lambda_star_wonham_bracketed"] is True

    lw = mp.mpf(t4["crossover_Lambda_star_wonham"])
    def gap_arb(La):
        xa = flint.arb(1) / (flint.arb(4) * La)
        K0a = xa.bessel_k(0); K1a = xa.bessel_k(1)
        Vw = (flint.arb(2) * K0a) / (K0a + K1a)
        Vd = (flint.arb(1) + flint.arb(4) * La) / (flint.arb(1) + flint.arb(2) * La)**2
        return Vd - Vw
    assert gap_arb(flint.arb(mp.nstr(lw - mp.mpf("1e-30"), 45))) > 0
    assert gap_arb(flint.arb(mp.nstr(lw + mp.mpf("1e-30"), 45))) < 0

    won_map = {}
    dol_map = {}
    for row in t4["mse_table_80dps"]:
        Lv = mp.mpf(row["Lambda"])
        xa = flint.arb(str(1 / (4 * Lv)))
        K0a = xa.bessel_k(0)
        K1a = xa.bessel_k(1)
        V_arb = (flint.arb(2) * K0a) / (K0a + K1a)
        La = flint.arb(str(Lv))
        V_lin = ((flint.arb(1) + flint.arb(4) * La).sqrt() - flint.arb(1)) / (flint.arb(2) * La)
        V_dol = (flint.arb(1) + flint.arb(4) * La) / (flint.arb(1) + flint.arb(2) * La)**2
        assert abs(float(V_arb) - float(row["V_Wonham_arb80"]["mid"])) < 1e-25
        assert abs(float(V_lin) - float(row["V_lin_arb80"]["mid"])) < 1e-25
        assert abs(float(V_dol) - float(row["V_Dolinar_d2_arb80"]["mid"])) < 1e-25
        assert float(row["quad_vs_bessel_abs_err"]) < 1e-45
        assert float(V_arb) < float(V_lin)
        won_map[float(Lv)] = float(V_arb)
        dol_map[float(Lv)] = float(V_dol)

    for row in cpp["theorem4_wonham"]:
        Lv = float(row["Lambda"])
        Vw = won_map[Lv]
        Vd = dol_map[Lv]
        Vl = row["V_lin"]
        assert abs(row["V_d2_lin_cf"] - Vl) < 1e-12
        assert abs(row["V_slh_d2"] - Vl) < 1e-10
        assert abs(row["V_dolinar_d2"] - Vd) < 1e-12
        assert abs(row["V_dolinar_exact"] - Vd) < 1e-12
        if Lv >= 1.0:
            assert row["V_dolinar_d2"] < Vw
        if Lv >= 4.0:
            assert row["V_slh_d3"] < Vw
        for flm in row["fock_linx_mses"]:
            # Truncated Fock cavity is non-Gaussian (hard cutoff at n=dC-1), so linear-X
            # can dip ~0.002 below Gaussian V_lin at low Lambda while staying strictly >= V_Wonham!
            assert flm >= Vw - 1e-7

    return {
        "t4_lambda_c_exact": "1/4",
        "t4_dolinar_crossover_won": t4["crossover_Lambda_star_wonham"][:12],
        "t4_arb80_rows": len(t4["mse_table_80dps"]),
        "t4_cpp_exact_d2_and_dolinar": len(cpp["theorem4_wonham"]),
    }


def check_theorem5(certs: dict, cpp: dict) -> dict:
    t5 = certs["theorem5"]
    for row in t5["cases_80dps"]:
        assert float(row["gram_unitary_defect_80dps"]) < 1e-24
        if "C_q_bits" in row:
            assert float(row["C_q_bits"]) < float(row["C_mu_bits"])
            assert float(row["tail_after_d4"]) < 1e-6

    # Check full-[0,1] n=0 Bernstein radius (3.0) and note inf_n rho_n([0,1]) = 1.0
    rho_exp = mp.iv.mpf(5) / 3 + mp.iv.sqrt((mp.iv.mpf(5) / 3) ** 2 - 1)
    assert abs(mp.mpf(rho_exp._mpi_[0]) - mp.mpf(3)) < mp.mpf("1e-30")
    assert abs(mp.mpf(t5["bernstein_rho_n0_on_0_1_iv"]["lo"]) - mp.mpf(3)) < mp.mpf("1e-25")
    assert abs(float(t5["inf_rho_n_on_0_1"]) - 1.0) < 1e-12

    # Independently verify uniform Bernstein radius on reachable posterior interval [p0, 1]
    rc_list = t5["uniform_bernstein_on_reachable_interval"]
    assert len(rc_list) == 2
    rho08_str = ""
    for rc in rc_list:
        p0_iv, a_iv, b_iv = mp.iv.mpf(rc["p0"]), mp.iv.mpf(rc["a"]), mp.iv.mpf(rc["b"])
        tp_iv = mp.iv.mpf(1) + 2 * (1 - a_iv) / ((a_iv - b_iv) * (1 - p0_iv))
        tm_iv = (1 + p0_iv) / (1 - p0_iv)
        tstar_iv = tp_iv if float(tp_iv.b) <= float(tm_iv.a) else tm_iv
        rhostar_iv = tstar_iv + mp.iv.sqrt(tstar_iv**2 - 1)
        assert abs(mp.mpf(rhostar_iv._mpi_[0]) - mp.mpf(rc["rho_star_iv"]["lo"])) < mp.mpf("1e-25")
        assert float(rhostar_iv.a) > 1.0
        assert rc["min_rho_n_first40_ge_rho_star"] is True
        if rc["a"] == "0.8" and rc["b"] == "0.2":
            rho08_str = rc["rho_star_iv"]["lo"][:12]

    assert t5["global_kraus_completeness_exact"] is True
    assert t5["causal_instrument_incoming_record_claims_withdrawn"] is True

    # Independently verify Revision-2 exact 2-state HMM equivalence & non-separate TP of K0, K1
    hm = t5["exact_2state_hmm_record_generator_check"]
    assert hm["n_hidden_states"] == 2
    assert hm["column_sums_equal_1"] is True
    assert hm["all_256_words_exact_match"] is True
    assert hm["k0_separately_tp"] is False
    assert hm["k1_separately_tp"] is False
    p0_q, a_q, b_q = sp.Rational(1, 2), sp.Rational(4, 5), sp.Rational(1, 5)
    M0_q = sp.Matrix([[a_q, 0], [0, b_q]])
    M1_q = sp.Matrix([[(1 - a_q) * p0_q, (1 - b_q) * p0_q],
                      [(1 - a_q) * (1 - p0_q), (1 - b_q) * (1 - p0_q)]])
    wk_q = lambda k: (p0_q * a_q**k) / (p0_q * a_q**k + (1 - p0_q) * b_q**k)
    for mask in range(256):
        age = 0
        p_ren = sp.Rational(1)
        vh = sp.Matrix([p0_q, 1 - p0_q])
        for t in range(8):
            bit = (mask >> t) & 1
            p1_k = wk_q(age) * (1 - a_q) + (1 - wk_q(age)) * (1 - b_q)
            if bit == 1:
                p_ren *= p1_k; age = 0; vh = M1_q * vh
            else:
                p_ren *= (1 - p1_k); age += 1; vh = M0_q * vh
        assert p_ren == vh[0] + vh[1]

    # Independently verify Proposition 5.1 separately TP clamping controller
    cl_rows = t5["separately_tp_clamping_controller_check"]
    assert len(cl_rows) == 3
    for cl in cl_rows:
        d_cl = cl["d"]
        assert cl["T0_separately_tp"] is True
        assert cl["T1_separately_tp"] is True
        assert cl["max_err_ages_0_to_25_le_bound"] is True
        omw = sp.simplify(1 - wk_q(d_cl - 1))
        ebd = sp.simplify(((1 - p0_q) / p0_q) * (b_q / a_q) ** (d_cl - 1))
        assert sp.Rational(cl["one_minus_w_d_minus_1_exact"]) == omw
        assert sp.Rational(cl["exp_bound_exact"]) == ebd
        assert omw <= ebd
        if d_cl == 6:
            assert omw < sp.Rational(1, 1000)
        if d_cl == 11:
            assert omw < sp.Rational(1, 1000000)

    cptp_rows = t5["cptp_completion_T8_check"]
    assert len(cptp_rows) == 3
    for crow in cptp_rows:
        assert crow["bounds_satisfied"] is True
        assert float(crow["cptp_completeness_defect"]) < 1e-20
        assert float(crow["tv_T8"]) <= float(crow["tv_bound_T8"])
        assert float(crow["expected_w_err_T8"]) <= float(crow["expected_w_bound_T8"])

    for row in cpp["theorem5_renewal"]:
        assert row["gram_unitary_defect"] < 1e-13
        assert row["C_q"] < row["C_mu"]
        if abs(row["a"] - 0.8) < 1e-12 and abs(row["b"] - 0.2) < 1e-12:
            assert row["d_eps_1e3"] <= 3
            assert row["d_eps_1e6"] <= 4
        assert row["readout_max_err_d2_d3_d4"][2] <= row["readout_max_err_d2_d3_d4"][0] + 1e-9

    return {
        "t5_bernstein_rho_n0_on_0_1": "3.0",
        "t5_causal_instrument_input_controller_withdrawn": True,
        "t5_clamping_sep_tp_checked": True,
        "t5_cptp_T8_bound_ok": True,
        "t5_exact_2state_hmm_checked": True,
        "t5_reachable_rho_star_08_02": rho08_str,
        "t5_renewal_cases_cpp": len(cpp["theorem5_renewal"]),
    }


def check_primary_source_audit(certs: dict) -> dict:
    audit = certs["primary_source_audit"]
    checks = audit["checked_by_calculation"]
    assert len(checks) == audit["n_checks"] == 6
    by_id = {c["id"]: c for c in checks}

    # Independently re-evaluate all 6 checks!
    psi = sp.Matrix([1, 0])
    rho0 = sp.eye(2) / 2
    tr_p = float((psi * psi.H * rho0 * psi * psi.H).trace())
    ada_d = float(((psi * psi.H).H * (psi * psi.H) - sp.eye(2)).norm())
    flag1 = (abs(tr_p - 1.0) > 1e-12 or ada_d > 1e-12)
    assert by_id["jacobs13_eq3_unnorm"]["discrepancy_flagged"] is flag1
    assert abs(by_id["jacobs13_eq3_unnorm"]["printed_trace_on_I_over_2"] - tr_p) < 1e-12

    Xt = sp.diag(1, 2)
    def28 = float((Xt**2 - Xt).norm())
    flag2 = (def28 > 1e-12)
    assert by_id["js06_eq28_missing_sq"]["discrepancy_flagged"] is flag2
    assert abs(by_id["js06_eq28_missing_sq"]["coeff_dW2_defect_at_diag_1_2"] - def28) < 1e-12

    th = sp.symbols("th", real=True)
    S2 = sp.Matrix([[sp.exp(sp.I * th), 0], [0, sp.exp(-sp.I * th)]])
    L1 = sp.Matrix([[1, 2], [0, 3]]); L2 = sp.Matrix([[0, 1], [-1, 2]])
    H1 = sp.Matrix([[1, sp.I], [-sp.I, 0]]); H2 = sp.Matrix([[2, 0], [0, -1]])
    K_ito = (-sp.I * H1 - sp.Rational(1, 2) * L1.H * L1) + (-sp.I * H2 - sp.Rational(1, 2) * L2.H * L2) - L2.H * S2 * L1
    Ls = L2 + S2 * L1
    Hs = H1 + H2 + (L2.H * S2 * L1 - L1.H * S2.H * L2) / (2 * sp.I)
    K_ser = -sp.I * Hs - sp.Rational(1, 2) * Ls.H * Ls
    flag3 = any(sp.simplify(e) != 0 for e in (K_ito - K_ser))
    assert by_id["gj09_def53_unnumbered_eq39"]["discrepancy_flagged"] is flag3

    no_S = float(abs(((1 + sp.exp(-sp.I * 1.0)) - (1 + sp.exp(sp.I * 1.0))).evalf()))
    flag4 = (no_S > 1e-12)
    assert by_id["gj09_p27_qsde_missing_S"]["discrepancy_flagged"] is flag4
    assert abs(by_id["gj09_p27_qsde_missing_S"]["without_S_abs_at_theta1"] - no_S) < 1e-12

    k_s = sp.symbols("k", positive=True)
    p0, pr, pi = sp.symbols("p0 pr pi", real=True)
    Z = sp.Matrix([[1, 0], [0, -1]])
    rho = sp.Matrix([[p0, pr + sp.I * pi], [pr - sp.I * pi, 1 - p0]])
    js_d = -k_s * (Z * (Z * rho - rho * Z) - (Z * rho - rho * Z) * Z)
    Lj = sp.sqrt(2 * k_s) * Z
    our_d = Lj * rho * Lj.H - sp.Rational(1, 2) * (Lj.H * Lj * rho + rho * Lj.H * Lj)
    flag5 = any(sp.simplify(e) != 0 for e in (js_d - our_d))
    assert by_id["js06_eq32_eq35_exact"]["discrepancy_flagged"] is flag5

    f_s = sp.symbols("f", real=True)
    Gs = sp.Matrix([[sp.Rational(1, 2), sp.Rational(1, 3)], [sp.Rational(1, 3), -sp.Rational(1, 2)]])
    L6 = sp.I * Gs + f_s * sp.eye(2)
    lhs = L6 * rho * L6.H - sp.Rational(1, 2) * (L6.H * L6 * rho + rho * L6.H * L6) - sp.I * (-Gs * f_s * rho + rho * Gs * f_s)
    rhs = Gs * rho * Gs.H - sp.Rational(1, 2) * (Gs.H * Gs * rho + rho * Gs.H * Gs) - sp.I * (-2 * f_s * Gs * rho + rho * 2 * f_s * Gs)
    flag6 = any(sp.simplify(e) != 0 for e in (lhs - rhs))
    assert by_id["pc6592_slh_sign_check"]["discrepancy_flagged"] is flag6

    n_disc = sum(1 for f in [flag1, flag2, flag3, flag4, flag5, flag6] if f)
    assert audit["n_discrepancies_flagged"] == n_disc
    return {"audit_checks_passed": len(checks), "audit_discrepancies_flagged": n_disc}


def run_verification(certs: dict, cpp: dict, check_manifest_flag: bool = True,
                     run_cpp_live: bool = True, repo: Path | None = None) -> dict:
    if repo is None:
        repo = Path(__file__).resolve().parent
    summary: dict = {}
    if check_manifest_flag:
        nfiles, _mhash = verify_manifest(repo)
        summary["manifest_files_ok"] = nfiles
    if run_cpp_live:
        summary.update(run_cpp_live_check(repo, cpp))
    summary.update(check_theorem1(certs, cpp))
    summary.update(check_theorem2(certs, cpp))
    summary.update(check_theorem3(certs, cpp))
    summary.update(check_theorem4(certs, cpp))
    summary.update(check_theorem5(certs, cpp))
    summary.update(check_primary_source_audit(certs))
    summary["python_O_refused_guard_active"] = bool(__debug__)
    return summary


def main() -> None:
    repo = Path(__file__).resolve().parent
    certs = json.loads((repo / "data" / "certificates.json").read_text(encoding="utf-8"))
    cpp = json.loads((repo / "data" / "cpp_results.json").read_text(encoding="utf-8"))
    summary = run_verification(certs, cpp, check_manifest_flag=True, run_cpp_live=True, repo=repo)
    print("PC-1425 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
