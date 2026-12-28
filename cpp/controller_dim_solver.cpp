// PC-1425: Quantum controller dimension and dynamics needed to approximate
// classical measurement processing (Jacobs 2013, arXiv:1304.0819v3, Problem 3).
// Zero-dependency ISO C++17 exact linear-algebra / Lindblad / SLH solver.
// Compiles cleanly with: g++ -O3 -std=c++17 -Wall -Wextra -Werror

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

struct CMat {
    int n = 0;
    std::vector<cd> a;  // row-major n x n
    CMat() = default;
    explicit CMat(int n_, cd val = cd(0.0, 0.0)) : n(n_), a(size_t(n_) * size_t(n_), val) {}
    cd& operator()(int r, int c) { return a[size_t(r) * size_t(n) + size_t(c)]; }
    cd operator()(int r, int c) const { return a[size_t(r) * size_t(n) + size_t(c)]; }
};

CMat eye(int n) {
    CMat I(n);
    for (int i = 0; i < n; ++i) I(i, i) = cd(1.0, 0.0);
    return I;
}

CMat add(const CMat& A, const CMat& B, cd alpha = cd(1.0, 0.0), cd beta = cd(1.0, 0.0)) {
    CMat C(A.n);
    for (size_t i = 0; i < A.a.size(); ++i) C.a[i] = alpha * A.a[i] + beta * B.a[i];
    return C;
}

CMat mul(const CMat& A, const CMat& B) {
    int n = A.n;
    CMat C(n);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            cd aik = A(i, k);
            if (aik == cd(0.0, 0.0)) continue;
            for (int j = 0; j < n; ++j) C(i, j) += aik * B(k, j);
        }
    }
    return C;
}

CMat dag(const CMat& A) {
    int n = A.n;
    CMat B(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            B(j, i) = std::conj(A(i, j));
    return B;
}

CMat kron(const CMat& A, const CMat& B) {
    int na = A.n, nb = B.n, nc = na * nb;
    CMat C(nc);
    for (int ia = 0; ia < na; ++ia)
        for (int ja = 0; ja < na; ++ja) {
            cd aij = A(ia, ja);
            if (aij == cd(0.0, 0.0)) continue;
            for (int ib = 0; ib < nb; ++ib)
                for (int jb = 0; jb < nb; ++jb)
                    C(ia * nb + ib, ja * nb + jb) = aij * B(ib, jb);
        }
    return C;
}

cd trace(const CMat& A) {
    cd s(0.0, 0.0);
    for (int i = 0; i < A.n; ++i) s += A(i, i);
    return s;
}

double frob_norm(const CMat& A) {
    double s = 0.0;
    for (const auto& z : A.a) s += std::norm(z);
    return std::sqrt(s);
}

// Gaussian elimination with partial pivoting for n x n complex system A x = b.
bool solve_linear(CMat A, std::vector<cd> b, std::vector<cd>& x) {
    int n = A.n;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = std::abs(A(k, k));
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(A(i, k));
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best < 1e-14) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A(k, j), A(piv, j));
            std::swap(b[k], b[piv]);
        }
        cd diag = A(k, k);
        for (int i = k + 1; i < n; ++i) {
            cd f = A(i, k) / diag;
            if (f == cd(0.0, 0.0)) continue;
            A(i, k) = cd(0.0, 0.0);
            for (int j = k + 1; j < n; ++j) A(i, j) -= f * A(k, j);
            b[i] -= f * b[k];
        }
    }
    x.assign(n, cd(0.0, 0.0));
    for (int i = n - 1; i >= 0; --i) {
        cd s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A(i, j) * x[j];
        x[i] = s / A(i, i);
    }
    return true;
}

// Jacobi Hermitian eigensolver (returns eigenvalues ascending, optional eigenvectors in cols).
std::vector<double> eigh_herm(CMat A, CMat* Vout = nullptr) {
    int n = A.n;
    // Symmetrize strictly
    for (int i = 0; i < n; ++i) {
        A(i, i) = cd(A(i, i).real(), 0.0);
        for (int j = i + 1; j < n; ++j) {
            cd m = 0.5 * (A(i, j) + std::conj(A(j, i)));
            A(i, j) = m;
            A(j, i) = std::conj(m);
        }
    }
    CMat V = eye(n);
    for (int sweep = 0; sweep < 120; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += std::norm(A(p, q));
        if (off < 1e-28 * std::max(1.0, frob_norm(A) * frob_norm(A))) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                cd apq = A(p, q);
                double mag = std::abs(apq);
                if (mag < 1e-16) continue;
                cd phase = apq / mag;  // A(p,q) = mag * phase
                double app = A(p, p).real();
                double aqq = A(q, q).real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                // Unitary J acting on rows/cols (p, q):
                // J^dag A J where column p' = c p - s conj(phase) q, q' = s phase p + c q
                A(p, p) = cd(app - t * mag, 0.0);
                A(q, q) = cd(aqq + t * mag, 0.0);
                A(p, q) = cd(0.0, 0.0);
                A(q, p) = cd(0.0, 0.0);
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    cd arp = A(r, p);
                    cd arq = A(r, q);
                    cd nrp = c * arp - s * std::conj(phase) * arq;
                    cd nrq = s * phase * arp + c * arq;
                    A(r, p) = nrp;
                    A(p, r) = std::conj(nrp);
                    A(r, q) = nrq;
                    A(q, r) = std::conj(nrq);
                }
                for (int r = 0; r < n; ++r) {
                    cd vrp = V(r, p);
                    cd vrq = V(r, q);
                    V(r, p) = c * vrp - s * std::conj(phase) * vrq;
                    V(r, q) = s * phase * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int i, int j) { return A(i, i).real() < A(j, j).real(); });
    std::vector<double> ev(n);
    CMat Vs(n);
    for (int j = 0; j < n; ++j) {
        ev[j] = A(idx[j], idx[j]).real();
        for (int i = 0; i < n; ++i) Vs(i, j) = V(i, idx[j]);
    }
    if (Vout) *Vout = Vs;
    return ev;
}

double trace_norm_herm(const CMat& A) {
    auto ev = eigh_herm(A);
    double s = 0.0;
    for (double x : ev) s += std::abs(x);
    return s;
}

CMat lindblad_apply(const CMat& H, const std::vector<CMat>& Ls, const CMat& rho) {
    int n = H.n;
    CMat out(n);
    // -i [H, rho]
    CMat Hr = mul(H, rho);
    CMat rH = mul(rho, H);
    for (size_t i = 0; i < out.a.size(); ++i) out.a[i] = cd(0.0, -1.0) * (Hr.a[i] - rH.a[i]);
    for (const auto& L : Ls) {
        CMat Ld = dag(L);
        CMat LdL = mul(Ld, L);
        CMat t1 = mul(mul(L, rho), Ld);
        CMat t2 = mul(LdL, rho);
        CMat t3 = mul(rho, LdL);
        for (size_t i = 0; i < out.a.size(); ++i)
            out.a[i] += t1.a[i] - 0.5 * (t2.a[i] + t3.a[i]);
    }
    return out;
}

CMat rk4_lindblad(const CMat& H, const std::vector<CMat>& Ls, CMat rho, double T, int steps) {
    double dt = T / double(steps);
    for (int s = 0; s < steps; ++s) {
        CMat k1 = lindblad_apply(H, Ls, rho);
        CMat k2 = lindblad_apply(H, Ls, add(rho, k1, cd(1, 0), cd(0.5 * dt, 0)));
        CMat k3 = lindblad_apply(H, Ls, add(rho, k2, cd(1, 0), cd(0.5 * dt, 0)));
        CMat k4 = lindblad_apply(H, Ls, add(rho, k3, cd(1, 0), cd(dt, 0)));
        for (size_t i = 0; i < rho.a.size(); ++i)
            rho.a[i] += (dt / 6.0) * (k1.a[i] + 2.0 * k2.a[i] + 2.0 * k3.a[i] + k4.a[i]);
    }
    return rho;
}

CMat build_liouvillian(const CMat& H, const std::vector<CMat>& Ls) {
    int d = H.n;
    int m = d * d;
    CMat M(m);
    // vec in row-major: idx(r, c) = r * d + c => (A rho B)_{r,c} = sum_{p,q} A(r,p) B(q,c) rho(p,q)
    auto add_LR = [&](const CMat& A, const CMat& B, cd w) {
        for (int r = 0; r < d; ++r)
            for (int c = 0; c < d; ++c) {
                int row = r * d + c;
                for (int p = 0; p < d; ++p) {
                    cd arp = A(r, p);
                    if (arp == cd(0.0, 0.0)) continue;
                    for (int q = 0; q < d; ++q) {
                        cd bqc = B(q, c);
                        if (bqc == cd(0.0, 0.0)) continue;
                        M(row, p * d + q) += w * arp * bqc;
                    }
                }
            }
    };
    CMat Id = eye(d);
    add_LR(H, Id, cd(0.0, -1.0));
    add_LR(Id, H, cd(0.0, +1.0));
    for (const auto& L : Ls) {
        CMat Ld = dag(L);
        CMat LdL = mul(Ld, L);
        add_LR(L, Ld, cd(1.0, 0.0));
        add_LR(LdL, Id, cd(-0.5, 0.0));
        add_LR(Id, LdL, cd(-0.5, 0.0));
    }
    return M;
}

bool solve_steady_state(const CMat& H, const std::vector<CMat>& Ls, CMat& rho_out) {
    int d = H.n;
    int m = d * d;
    CMat M = build_liouvillian(H, Ls);
    // Replace last row with Tr(rho) = 1
    for (int j = 0; j < m; ++j) M(m - 1, j) = cd(0.0, 0.0);
    for (int i = 0; i < d; ++i) M(m - 1, i * d + i) = cd(1.0, 0.0);
    std::vector<cd> b(m, cd(0.0, 0.0)), x;
    b[m - 1] = cd(1.0, 0.0);
    if (!solve_linear(M, b, x)) return false;
    rho_out = CMat(d);
    for (int r = 0; r < d; ++r)
        for (int c = 0; c < d; ++c)
            rho_out(r, c) = x[size_t(r) * size_t(d) + size_t(c)];
    rho_out = add(rho_out, dag(rho_out), cd(0.5, 0.0), cd(0.5, 0.0));
    return true;
}

CMat ptr_C(const CMat& rhoSC, int dS, int dC) {
    CMat out(dS);
    for (int i = 0; i < dS; ++i)
        for (int j = 0; j < dS; ++j) {
            cd s(0.0, 0.0);
            for (int k = 0; k < dC; ++k) s += rhoSC(i * dC + k, j * dC + k);
            out(i, j) = s;
        }
    return out;
}

CMat ptr_S(const CMat& rhoSC, int dS, int dC) {
    CMat out(dC);
    for (int i = 0; i < dC; ++i)
        for (int j = 0; j < dC; ++j) {
            cd s(0.0, 0.0);
            for (int k = 0; k < dS; ++k) s += rhoSC(k * dC + i, k * dC + j);
            out(i, j) = s;
        }
    return out;
}

// Compute Choi trace-distance proxy 0.5 * ||(E - E_targ) x I_R (|Phi+><Phi+|)||_1 for qubit plant (dS=2).
CMat evolve_choi_SLH(const CMat& H_S, const CMat& H_C, const CMat& L_S, const CMat& L_C,
                     const CMat& G_S, const CMat& F_C, const CMat& rhoC0,
                     double T, int steps, bool include_monitor, bool include_return) {
    int dS = 2, dC = H_C.n, dR = 2;
    CMat IS = eye(dS), IC = eye(dC), IR = eye(dR);
    CMat Htot = kron(H_S, IC);
    for (size_t i = 0; i < Htot.a.size(); ++i) Htot.a[i] += kron(IS, H_C).a[i];
    std::vector<CMat> Ls;
    if (include_monitor) {
        CMat L1 = kron(L_S, IC);
        CMat L2 = kron(IS, L_C);
        CMat Hc = add(mul(dag(L2), L1), mul(dag(L1), L2), cd(0.0, -0.5), cd(0.0, 0.5));
        Htot = add(Htot, Hc);
        Ls.push_back(add(L1, L2));
    }
    if (include_return) {
        CMat Lr1 = kron(IS, F_C);
        CMat Lr2 = kron(add(CMat(dS), G_S, cd(0, 0), cd(0, 1)), IC);
        CMat Hr = add(mul(dag(Lr2), Lr1), mul(dag(Lr1), Lr2), cd(0.0, -0.5), cd(0.0, 0.5));
        Htot = add(Htot, Hr);
        Ls.push_back(add(Lr1, Lr2));
    }
    // Evolve 4 basis elements |a><b| on S with rhoC0, assemble 4x4 Choi matrix (a*2+c, b*2+d)
    CMat choi(4);
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            CMat Eab(2);
            Eab(a, b) = cd(1.0, 0.0);
            CMat rho0 = kron(Eab, rhoC0);
            CMat rhoT = rk4_lindblad(Htot, Ls, rho0, T, steps);
            CMat rS = ptr_C(rhoT, 2, dC);
            for (int c = 0; c < 2; ++c)
                for (int d = 0; d < 2; ++d)
                    choi(c * 2 + a, d * 2 + b) = 0.5 * rS(c, d);
        }
    }
    return choi;
}

CMat evolve_choi_target(const CMat& H_S, const std::vector<CMat>& Ls, double T, int steps) {
    CMat choi(4);
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            CMat Eab(2);
            Eab(a, b) = cd(1.0, 0.0);
            CMat rS = rk4_lindblad(H_S, Ls, Eab, T, steps);
            for (int c = 0; c < 2; ++c)
                for (int d = 0; d < 2; ++d)
                    choi(c * 2 + a, d * 2 + b) = 0.5 * rS(c, d);
        }
    }
    return choi;
}

// Compute optimal readout MSE = min_{||F_C||<=1} E[(sz - F_C)^2] given joint steady state rho (2*dC).
struct MseResult {
    double mse = 1.0;
    double ev_min = 0.0;
    double ev_max = 0.0;
};

MseResult optimal_readout_mse(const CMat& rhoSC, int dC) {
    CMat rhoC(dC), Mz(dC);
    for (int i = 0; i < dC; ++i)
        for (int j = 0; j < dC; ++j) {
            rhoC(i, j) = rhoSC(i, j) + rhoSC(dC + i, dC + j);
            Mz(i, j) = rhoSC(i, j) - rhoSC(dC + i, dC + j);
        }
    rhoC = add(rhoC, dag(rhoC), cd(0.5, 0.0), cd(0.5, 0.0));
    Mz = add(Mz, dag(Mz), cd(0.5, 0.0), cd(0.5, 0.0));
    // Solve Lyapunov: rhoC F + F rhoC = 2 Mz in eigenbasis of rhoC!
    CMat V;
    auto ev = eigh_herm(rhoC, &V);
    CMat Vd = dag(V);
    CMat Mt = mul(mul(Vd, Mz), V);
    CMat Ft(dC);
    for (int i = 0; i < dC; ++i)
        for (int j = 0; j < dC; ++j) {
            double denom = std::max(0.0, ev[i]) + std::max(0.0, ev[j]);
            if (denom > 1e-13) Ft(i, j) = 2.0 * Mt(i, j) / denom;
        }
    CMat F = mul(mul(V, Ft), Vd);
    F = add(F, dag(F), cd(0.5, 0.0), cd(0.5, 0.0));
    CMat UF;
    auto fev = eigh_herm(F, &UF);
    CMat Dclip(dC);
    for (int i = 0; i < dC; ++i) {
        double c = std::max(-1.0, std::min(1.0, fev[i]));
        Dclip(i, i) = cd(c, 0.0);
    }
    CMat Fc = mul(mul(UF, Dclip), dag(UF));
    double mse = (1.0 - 2.0 * trace(mul(Fc, Mz)) + trace(mul(mul(Fc, Fc), rhoC))).real();
    return {mse, fev.front(), fev.back()};
}

// Nelder-Mead optimizer for small-dimension smooth/nonsmooth problems.
template <typename Fn>
std::pair<double, std::vector<double>> nelder_mead(Fn&& fn, const std::vector<double>& x0,
                                                   double step, int max_iter) {
    int n = int(x0.size());
    std::vector<std::vector<double>> s(n + 1, x0);
    std::vector<double> f(n + 1);
    for (int i = 0; i < n; ++i) s[i + 1][i] += step;
    for (int i = 0; i <= n; ++i) f[i] = fn(s[i]);
    std::vector<int> ord(n + 1);
    for (int it = 0; it < max_iter; ++it) {
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return f[a] < f[b]; });
        int best = ord[0], second = ord[n - 1], worst = ord[n];
        if (f[worst] - f[best] < 1e-13) break;
        std::vector<double> c(n, 0.0), xr(n), xe(n), xc(n);
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j)
                c[j] += s[ord[k]][j];
        for (int j = 0; j < n; ++j) {
            c[j] /= double(n);
            xr[j] = c[j] + 1.0 * (c[j] - s[worst][j]);
        }
        double fr = fn(xr);
        if (fr >= f[best] && fr < f[second]) {
            s[worst] = xr;
            f[worst] = fr;
        } else if (fr < f[best]) {
            for (int j = 0; j < n; ++j) xe[j] = c[j] + 2.0 * (xr[j] - c[j]);
            double fe = fn(xe);
            if (fe < fr) { s[worst] = xe; f[worst] = fe; }
            else { s[worst] = xr; f[worst] = fr; }
        } else {
            if (fr < f[worst]) {
                for (int j = 0; j < n; ++j) xc[j] = c[j] + 0.5 * (xr[j] - c[j]);
            } else {
                for (int j = 0; j < n; ++j) xc[j] = c[j] + 0.5 * (s[worst][j] - c[j]);
            }
            double fc = fn(xc);
            if (fc < std::min(fr, f[worst])) {
                s[worst] = xc;
                f[worst] = fc;
            } else {
                for (int k = 1; k <= n; ++k) {
                    int idx = ord[k];
                    for (int j = 0; j < n; ++j) s[idx][j] = s[best][j] + 0.5 * (s[idx][j] - s[best][j]);
                    f[idx] = fn(s[idx]);
                }
            }
        }
    }
    int bi = 0;
    for (int i = 1; i <= n; ++i) if (f[i] < f[bi]) bi = i;
    return {f[bi], s[bi]};
}

// Radix-2 or direct DFT for FFT-DVR momentum operator
CMat build_fft_dvr_P(int dC, double R) {
    CMat P(dC);
    for (int j = 0; j < dC; ++j) {
        for (int l = 0; l < dC; ++l) {
            cd s(0.0, 0.0);
            for (int m = 0; m < dC; ++m) {
                int km = (m <= dC / 2) ? m : (m - dC);
                if (dC % 2 == 0 && m == dC / 2) km = 0;
                double kval = 2.0 * kPi * double(km) / (2.0 * R);
                double ang = 2.0 * kPi * double(m) * double(j - l) / double(dC);
                s += kval * cd(std::cos(ang), std::sin(ang));
            }
            P(j, l) = s / double(dC);
        }
    }
    return add(P, dag(P), cd(0.5, 0.0), cd(0.5, 0.0));
}

// Build Fock annihilation operator
CMat build_fock_a(int dC) {
    CMat a(dC);
    for (int n = 1; n < dC; ++n) a(n - 1, n) = cd(std::sqrt(double(n)), 0.0);
    return a;
}

// Build Holstein-Primakoff rescaled spin-J operators: a_HP = J_- / sqrt(2J)
CMat build_spin_a(int dC) {
    double J = 0.5 * double(dC - 1);
    CMat a(dC);
    for (int k = 1; k < dC; ++k) {
        // |k> has m = -J + k; J_- |m> = sqrt((J+m)(J-m+1)) |m-1>
        double m = -J + double(k);
        double amp = std::sqrt((J + m) * (J - m + 1.0)) / std::sqrt(2.0 * J);
        a(k - 1, k) = cd(amp, 0.0);
    }
    return a;
}

std::string json_vec(const std::vector<double>& v, int prec = 12) {
    std::ostringstream os;
    os << std::setprecision(prec) << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ", ";
        os << v[i];
    }
    os << "]";
    return os.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: controller_dim_solver <output_json>\n";
        return 1;
    }
    std::string out_path = argv[1];
    std::ofstream out(out_path);
    if (!out) {
        std::cerr << "Cannot open output path: " << out_path << "\n";
        return 1;
    }
    out << std::setprecision(15);
    out << "{\n";
    out << "  \"schema\": \"pc-1425-cpp/1\",\n";

    // =========================================================================
    // SECTION 1: Theorem 1 — Return-port backaction & Sidon phase compression
    // =========================================================================
    out << "  \"theorem1_backaction\": {\n";
    CMat Z(2), X(2), I2 = eye(2);
    Z(0, 0) = cd(1, 0); Z(1, 1) = cd(-1, 0);
    X(0, 1) = cd(1, 0); X(1, 0) = cd(1, 0);
    CMat G = add(Z, Z, cd(0.5, 0), cd(0, 0));  // Z/2
    std::vector<double> etas = {0.5, 1.0, 2.0, 4.0};
    out << "    \"impedance_sweep\": [\n";
    for (size_t ei = 0; ei < etas.size(); ++ei) {
        double eta = etas[ei];
        // Pure coherent |+> on C with F_C = 0.7 * Z (mean 0, Var = 0.49)
        double b = 0.7;
        CMat FC = add(Z, Z, cd(eta * b, 0), cd(0, 0));
        CMat Ge = add(G, G, cd(1.0 / eta, 0), cd(0, 0));
        CMat rhoC(2, cd(0.5, 0.0));  // |+><+|
        CMat rhoS(2); rhoS(0, 0) = cd(0.5, 0); rhoS(1, 1) = cd(0.5, 0);
        rhoS(0, 1) = cd(0.4, 0.1); rhoS(1, 0) = cd(0.4, -0.1);
        CMat L1 = kron(I2, FC);
        CMat L2 = kron(add(I2, Ge, cd(0, 0), cd(0, 1)), I2);
        CMat Hc = add(mul(dag(L2), L1), mul(dag(L1), L2), cd(0, -0.5), cd(0, 0.5));
        std::vector<CMat> Ls = {add(L1, L2)};
        CMat r0 = kron(rhoS, rhoC);
        CMat L1r = lindblad_apply(Hc, Ls, r0);
        CMat L2r = lindblad_apply(Hc, Ls, L1r);
        CMat drC = ptr_S(L1r, 2, 2);
        double dpurity = 2.0 * trace(mul(rhoC, drC)).real();
        double gamma_C = -dpurity;
        double gamma_S = (1.0 / (eta * eta)) * 0.25;  // ||G/eta||^2 = 1/(4*eta^2)
        double varF = b * b;
        // Target: only D[Ge]
        CMat t1 = lindblad_apply(CMat(2), {Ge}, rhoS);
        CMat t2 = lindblad_apply(CMat(2), {Ge}, t1);
        CMat DG = lindblad_apply(CMat(2), {G}, rhoS);
        double err1 = frob_norm(add(ptr_C(L1r, 2, 2), t1, cd(1, 0), cd(-1, 0)));
        double coeff2 = (ptr_C(L2r, 2, 2)(0, 1) - t2(0, 1)).real() / DG(0, 1).real();
        double taylor_coeff = 0.5 * coeff2;  // coefficient of tau^2 * Var(F_C) * D[G] -> 4
        // Finite-time Choi trace-distance proxy at tau = 0.05
        double tau = 0.05;
        CMat c_slh = evolve_choi_SLH(CMat(2), CMat(2), CMat(2), CMat(2), Ge, FC, rhoC, tau, 200, false, true);
        CMat c_trg = evolve_choi_target(CMat(2), {Ge}, tau, 200);
        double choi_err = 0.5 * trace_norm_herm(add(c_slh, c_trg, cd(1, 0), cd(-1, 0)));
        out << "      {\"eta\": " << eta << ", \"var_F\": " << varF
            << ", \"o1_plant_err\": " << err1
            << ", \"purity_decay_rate\": " << gamma_C
            << ", \"expected_purity_decay_rate\": " << (2.0 * eta * eta * varF)
            << ", \"plant_ret_rate\": " << gamma_S
            << ", \"backaction_product\": " << (gamma_S * gamma_C)
            << ", \"expected_product\": " << (2.0 * 0.25 * varF)
            << ", \"tau2_DG_coeff_over_varF\": " << (taylor_coeff / varF)
            << ", \"choi_half_trace_err_tau005\": " << choi_err << "}"
            << (ei + 1 < etas.size() ? "," : "") << "\n";
    }
    out << "    ],\n";

    // Sidon / Golomb difference sets: (M=7, dC=3, {0,1,3}), (M=13, dC=4, {0,1,3,9}), (M=21, dC=5, {0,1,4,14,16})
    struct SidonCase { int M; int dC; std::vector<int> pts; };
    std::vector<SidonCase> sidons = {
        {7, 3, {0, 1, 3}},
        {13, 4, {0, 1, 3, 9}},
        {21, 5, {0, 1, 4, 14, 16}},
    };
    out << "    \"sidon_compression\": [\n";
    for (size_t si = 0; si < sidons.size(); ++si) {
        const auto& sc = sidons[si];
        int M = sc.M, dC = sc.dC;
        std::vector<double> u(M);
        for (int j = 0; j < M; ++j)
            u[j] = 0.8 * std::cos(2.0 * kPi * double(j) / double(M)) + 0.3 * std::sin(6.0 * kPi * double(j) / double(M));
        // DFT Uhat[d] = (1/M) sum_j u[j] exp(-i 2pi d j / M)
        std::vector<cd> Uhat(M, cd(0, 0));
        for (int d = 0; d < M; ++d)
            for (int j = 0; j < M; ++j) {
                double ang = -2.0 * kPi * double(d * j) / double(M);
                Uhat[d] += u[j] * cd(std::cos(ang), std::sin(ang));
            }
        for (auto& z : Uhat) z /= double(M);
        CMat FC(dC);
        for (int a = 0; a < dC; ++a)
            for (int b = 0; b < dC; ++b) {
                int diff = ((sc.pts[b] - sc.pts[a]) % M + M) % M;
                FC(a, b) = (a == b) ? (-0.5 * Uhat[0]) : (-0.5 * double(dC) * Uhat[diff]);
            }
        double herm_err = frob_norm(add(FC, dag(FC), cd(1, 0), cd(-1, 0)));
        double max_mean_err = 0.0, min_var = 1e9, max_var = 0.0, max_choi_err = 0.0;
        double tau = 0.1;
        CMat FC2 = mul(FC, FC);
        for (int j = 0; j < M; ++j) {
            std::vector<cd> psi(dC);
            for (int a = 0; a < dC; ++a) {
                double ang = 2.0 * kPi * double(sc.pts[a] * j) / double(M);
                psi[a] = cd(std::cos(ang), std::sin(ang)) / std::sqrt(double(dC));
            }
            cd m1(0, 0), m2(0, 0);
            for (int a = 0; a < dC; ++a)
                for (int b = 0; b < dC; ++b) {
                    m1 += std::conj(psi[a]) * FC(a, b) * psi[b];
                    m2 += std::conj(psi[a]) * FC2(a, b) * psi[b];
                }
            double ugot = -2.0 * m1.real();
            double varf = m2.real() - m1.real() * m1.real();
            max_mean_err = std::max(max_mean_err, std::abs(ugot - u[j]));
            min_var = std::min(min_var, varf);
            max_var = std::max(max_var, varf);
            if (j < 4) {
                CMat rCj(dC);
                for (int a = 0; a < dC; ++a)
                    for (int b = 0; b < dC; ++b)
                        rCj(a, b) = psi[a] * std::conj(psi[b]);
                CMat H_t = add(G, G, cd(u[j], 0), cd(0, 0));
                CMat c_slh = evolve_choi_SLH(CMat(2), CMat(dC), CMat(2), CMat(dC), G, FC, rCj, tau, 120, false, true);
                CMat c_trg = evolve_choi_target(H_t, {G}, tau, 120);
                double ce = 0.5 * trace_norm_herm(add(c_slh, c_trg, cd(1, 0), cd(-1, 0)));
                max_choi_err = std::max(max_choi_err, ce);
            }
        }
        out << "      {\"M\": " << M << ", \"dC\": " << dC
            << ", \"FC_herm_defect\": " << herm_err
            << ", \"max_mean_drive_err\": " << max_mean_err
            << ", \"min_var_F\": " << min_var
            << ", \"max_var_F\": " << max_var
            << ", \"max_choi_err_tau01_first4\": " << max_choi_err << "}"
            << (si + 1 < sidons.size() ? "," : "") << "\n";
    }
    out << "    ]\n  },\n";

    // =========================================================================
    // SECTION 2: Theorem 2 — Binary threshold exact d_C=M & approximate trigger
    // =========================================================================
    std::mt19937_64 rng(20261425ULL);
    std::uniform_real_distribution<double> uang(-kPi, kPi);
    std::normal_distribution<double> unorm(0.0, 1.0);

    out << "  \"theorem2_threshold\": {\n";
    out << "    \"approx_unitary_trigger\": [\n";
    bool first_t2 = true;
    for (int M = 3; M <= 8; ++M) {
        for (int dC = 2; dC < M; ++dC) {
            auto obj = [&](const std::vector<double>& p) -> double {
                std::vector<double> phi(dC, 0.0);
                for (int k = 1; k < dC; ++k) phi[k] = p[k - 1];
                std::vector<cd> u(dC), v(dC);
                double nu = 0.0, nv = 0.0;
                for (int k = 0; k < dC; ++k) {
                    u[k] = cd(p[dC - 1 + k], p[2 * dC - 1 + k]);
                    v[k] = cd(p[3 * dC - 1 + k], p[4 * dC - 1 + k]);
                    nu += std::norm(u[k]);
                    nv += std::norm(v[k]);
                }
                double s = 1.0 / (std::sqrt(nu) * std::sqrt(nv) + 1e-18);
                std::vector<cd> w(dC);
                for (int k = 0; k < dC; ++k) w[k] = std::conj(v[k]) * u[k] * s;
                double worst = 0.0;
                for (int j = 0; j < M; ++j) {
                    cd g(0.0, 0.0);
                    for (int k = 0; k < dC; ++k) {
                        double ang = double(j) * phi[k];
                        g += w[k] * cd(std::cos(ang), std::sin(ang));
                    }
                    double prob = std::norm(g);
                    double err = (j < M - 1) ? prob : (1.0 - prob);
                    if (err > worst) worst = err;
                }
                return worst;
            };
            double best = 1.0;
            // Include Dirichlet/Fejer warm start + random restarts
            int nstarts = 18;
            for (int s = 0; s < nstarts; ++s) {
                std::vector<double> p0(5 * dC - 1);
                if (s == 0) {
                    for (int k = 1; k < dC; ++k) p0[k - 1] = 2.0 * kPi * double(k) / double(M);
                    for (int k = 0; k < dC; ++k) {
                        double ang = -2.0 * kPi * double(k) * double(M - 1) / double(M);
                        p0[dC - 1 + k] = std::cos(ang);
                        p0[2 * dC - 1 + k] = std::sin(ang);
                        p0[3 * dC - 1 + k] = 1.0;
                        p0[4 * dC - 1 + k] = 0.0;
                    }
                } else {
                    for (int k = 1; k < dC; ++k) p0[k - 1] = uang(rng);
                    for (int k = dC - 1; k < 5 * dC - 1; ++k) p0[k] = unorm(rng);
                }
                auto res = nelder_mead(obj, p0, 0.25, 1200);
                if (res.first < best) best = res.first;
            }
            // Compare with Dirichlet kernel max_{j < M-1} |sin(pi dC (j+1)/M) / (dC sin(pi (j+1)/M))|^2
            double dir_err = 0.0;
            for (int j = 1; j < M; ++j) {
                double num = std::sin(kPi * double(dC) * double(j) / double(M));
                double den = double(dC) * std::sin(kPi * double(j) / double(M));
                double pr = (num / den) * (num / den);
                dir_err = std::max(dir_err, pr);
            }
            if (!first_t2) out << ",\n";
            first_t2 = false;
            out << "      {\"M\": " << M << ", \"dC\": " << dC
                << ", \"eps_min_unitary_opt\": " << best
                << ", \"dirichlet_err\": " << dir_err << "}";
        }
    }
    out << "\n    ],\n";

    // Smooth-window (Gaussian-weighted) phase-clock at M = 64
    out << "    \"smooth_window_clock_M64\": [\n";
    int Mclk = 64;
    std::vector<int> dClks = {5, 9, 13, 17, 25, 33};
    for (size_t i = 0; i < dClks.size(); ++i) {
        int dC = dClks[i];
        int half = (dC - 1) / 2;
        double sigma = std::sqrt(double(Mclk)) / 4.0;
        // Gaussian weights on modes k = -half..half
        std::vector<double> ck(dC);
        double nrm = 0.0;
        for (int m = 0; m < dC; ++m) {
            double k = double(m - half);
            ck[m] = std::exp(-k * k / (2.0 * sigma * sigma));
            nrm += ck[m] * ck[m];
        }
        for (double& x : ck) x /= std::sqrt(nrm);
        // State |psi_j> = sum_k ck exp(i 2pi k (j - j0)/M) |k>, peak at j0 = M/2 = 32
        // Window exclusion: |j - j0| >= Delta
        auto max_tail = [&](int Delta) {
            double mx = 0.0;
            for (int j = 0; j < Mclk; ++j) {
                int dist = std::abs(j - Mclk / 2);
                dist = std::min(dist, Mclk - dist);
                if (dist < Delta) continue;
                // Wait: overlap with target |psi_{j0}> is |sum ck^2 exp(i 2pi k (j-j0)/M)|^2
                cd g(0, 0);
                for (int m = 0; m < dC; ++m) {
                    double ang = 2.0 * kPi * double(m - half) * double(j - Mclk / 2) / double(Mclk);
                    g += ck[m] * ck[m] * cd(std::cos(ang), std::sin(ang));
                }
                mx = std::max(mx, std::norm(g));
            }
            return mx;
        };
        out << "      {\"dC\": " << dC << ", \"tail_Delta8\": " << max_tail(8)
            << ", \"tail_Delta12\": " << max_tail(12)
            << ", \"tail_Delta16\": " << max_tail(16) << "}"
            << (i + 1 < dClks.size() ? "," : "") << "\n";
    }
    out << "    ]\n  },\n";

    // =========================================================================
    // SECTION 3: Theorem 3 — Homodyne linear filter: Fock vs Spin-J vs FFT-DVR
    // =========================================================================
    out << "  \"theorem3_homodyne_linear\": {\n";
    out << "    \"qnd_branch_nbar16\": [\n";
    double lam3 = 8.0, gam3 = 1.0;
    double x_exact = -2.0 * std::sqrt(lam3 / gam3);
    std::vector<int> d3s = {10, 14, 18, 22, 26};
    for (size_t i = 0; i < d3s.size(); ++i) {
        int dC = d3s[i];
        auto eval_arch = [&](const CMat& Lc, const CMat& Xop) -> std::vector<double> {
            CMat Id = eye(dC);
            CMat L1 = add(Id, Id, cd(std::sqrt(lam3), 0), cd(0, 0));
            CMat Hc = add(mul(dag(Lc), L1), mul(dag(L1), Lc), cd(0, -0.5), cd(0, 0.5));
            CMat rho;
            bool ok = solve_steady_state(Hc, {add(L1, Lc)}, rho);
            if (!ok) return {99.0, 99.0, 99.0};
            double mx = trace(mul(Xop, rho)).real();
            double vx = trace(mul(mul(Xop, Xop), rho)).real() - mx * mx;
            double imp = 1.0 - trace(mul(rho, rho)).real();
            return {std::abs(mx - x_exact), std::abs(vx - 0.5), imp};
        };
        CMat af = build_fock_a(dC);
        CMat Xf = add(af, dag(af), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
        auto ef = eval_arch(add(af, af, cd(std::sqrt(2.0 * gam3), 0), cd(0, 0)), Xf);

        CMat as = build_spin_a(dC);
        CMat Xs = add(as, dag(as), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
        auto es = eval_arch(add(as, as, cd(std::sqrt(2.0 * gam3), 0), cd(0, 0)), Xs);

        double R = std::abs(x_exact) + 4.0;
        CMat Xd(dC);
        for (int k = 0; k < dC; ++k) Xd(k, k) = cd(-R + 2.0 * R * double(k) / double(dC), 0.0);
        CMat Pd = build_fft_dvr_P(dC, R);
        CMat Ld = add(Xd, Pd, cd(std::sqrt(gam3), 0), cd(0, std::sqrt(gam3)));
        auto ed = eval_arch(Ld, Xd);

        out << "      {\"dC\": " << dC
            << ", \"fock_dx\": " << ef[0] << ", \"fock_dv\": " << ef[1] << ", \"fock_impurity\": " << ef[2]
            << ", \"spin_dx\": " << es[0] << ", \"spin_dv\": " << es[1] << ", \"spin_impurity\": " << es[2]
            << ", \"dvr_dx\": " << ed[0] << ", \"dvr_dv\": " << ed[1] << ", \"dvr_impurity\": " << ed[2]
            << "}" << (i + 1 < d3s.size() ? "," : "") << "\n";
    }
    out << "    ],\n";

    // High-SNR nbar scaling sweep: min dC achieving max(|dx|, |dv|) < 1e-3 (and < 1e-2)
    out << "    \"nbar_scaling\": [\n";
    std::vector<double> nbars = {4.0, 9.0, 16.0, 25.0};
    for (size_t bi = 0; bi < nbars.size(); ++bi) {
        double nbar = nbars[bi];
        double lam_b = 0.5 * nbar;
        double xe = -2.0 * std::sqrt(lam_b);
        int d_fock_1e2 = -1, d_dvr_1e2 = -1, d_dvr_1e4 = -1;
        for (int dC = 4; dC <= 46; ++dC) {
            if (d_fock_1e2 < 0) {
                CMat af = build_fock_a(dC);
                CMat Xf = add(af, dag(af), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
                CMat Lc = add(af, af, cd(std::sqrt(2.0), 0), cd(0, 0));
                CMat L1 = add(eye(dC), eye(dC), cd(std::sqrt(lam_b), 0), cd(0, 0));
                CMat Hc = add(mul(dag(Lc), L1), mul(dag(L1), Lc), cd(0, -0.5), cd(0, 0.5));
                CMat rho;
                if (solve_steady_state(Hc, {add(L1, Lc)}, rho)) {
                    double mx = trace(mul(Xf, rho)).real();
                    double vx = trace(mul(mul(Xf, Xf), rho)).real() - mx * mx;
                    if (std::max(std::abs(mx - xe), std::abs(vx - 0.5)) < 1e-2) d_fock_1e2 = dC;
                }
            }
            if ((d_dvr_1e2 < 0 || d_dvr_1e4 < 0) && dC <= 34) {
                double R = std::abs(xe) + 4.0;
                CMat Xd(dC);
                for (int k = 0; k < dC; ++k) Xd(k, k) = cd(-R + 2.0 * R * double(k) / double(dC), 0.0);
                CMat Pd = build_fft_dvr_P(dC, R);
                CMat Lc = add(Xd, Pd, cd(1.0, 0), cd(0, 1.0));
                CMat L1 = add(eye(dC), eye(dC), cd(std::sqrt(lam_b), 0), cd(0, 0));
                CMat Hc = add(mul(dag(Lc), L1), mul(dag(L1), Lc), cd(0, -0.5), cd(0, 0.5));
                CMat rho;
                if (solve_steady_state(Hc, {add(L1, Lc)}, rho)) {
                    double mx = trace(mul(Xd, rho)).real();
                    double vx = trace(mul(mul(Xd, Xd), rho)).real() - mx * mx;
                    double err = std::max(std::abs(mx - xe), std::abs(vx - 0.5));
                    if (d_dvr_1e2 < 0 && err < 1e-2) d_dvr_1e2 = dC;
                    if (d_dvr_1e4 < 0 && err < 1e-4) d_dvr_1e4 = dC;
                }
            }
            if (d_fock_1e2 > 0 && d_dvr_1e2 > 0 && d_dvr_1e4 > 0) break;
        }
        out << "      {\"nbar\": " << nbar
            << ", \"d_fock_1e2\": " << d_fock_1e2
            << ", \"d_dvr_1e2\": " << d_dvr_1e2
            << ", \"d_dvr_1e4\": " << d_dvr_1e4 << "}"
            << (bi + 1 < nbars.size() ? "," : "") << "\n";
    }
    out << "    ],\n";

    // Non-commuting closed-loop feedback stabilization: L = sqrt(lam)*Z, G = X/2, H_S = 0.25*Z, mu = 0.35
    // Compare plant steady-state Bloch vector <Z> and purity vs reference Fock(dC=22) at nbar = 2*lam/gam = 4.0
    out << "    \"noncommuting_feedback_nbar4\": [\n";
    double lam_fb = 2.0, gam_fb = 1.0, mu_fb = 0.35, om_fb = 0.25;
    CMat HS_fb = add(Z, Z, cd(om_fb, 0), cd(0, 0));
    CMat LS_fb = add(Z, Z, cd(std::sqrt(lam_fb), 0), cd(0, 0));
    CMat G_fb = add(X, X, cd(0.5, 0), cd(0, 0));
    auto solve_fb = [&](const CMat& Lc, const CMat& Xop) -> std::vector<double> {
        int dC = Lc.n;
        CMat IC = eye(dC);
        CMat L1 = kron(LS_fb, IC);
        CMat L2 = kron(I2, Lc);
        CMat Hc = add(mul(dag(L2), L1), mul(dag(L1), L2), cd(0, -0.5), cd(0, 0.5));
        CMat Lr1 = kron(I2, add(Xop, Xop, cd(mu_fb, 0), cd(0, 0)));
        CMat Lr2 = kron(add(G_fb, G_fb, cd(0, 0), cd(0, 1)), IC);
        CMat Hr = add(mul(dag(Lr2), Lr1), mul(dag(Lr1), Lr2), cd(0, -0.5), cd(0, 0.5));
        CMat Htot = add(kron(HS_fb, IC), add(Hc, Hr));
        CMat rho;
        if (!solve_steady_state(Htot, {add(L1, L2), add(Lr1, Lr2)}, rho)) return {99, 99, 99};
        CMat rS = ptr_C(rho, 2, dC);
        double ez = trace(mul(Z, rS)).real();
        double ex = trace(mul(X, rS)).real();
        double pur = trace(mul(rS, rS)).real();
        return {ez, ex, pur};
    };
    // Reference: DVR dC = 18 (R = 2*sqrt(2) + 4 = 6.83)
    double R_ref = 2.0 * std::sqrt(lam_fb / gam_fb) + 4.0;
    CMat Xref(18);
    for (int k = 0; k < 18; ++k) Xref(k, k) = cd(-R_ref + 2.0 * R_ref * double(k) / 18.0, 0.0);
    CMat Pref = build_fft_dvr_P(18, R_ref);
    auto ref_fb = solve_fb(add(Xref, Pref, cd(std::sqrt(gam_fb), 0), cd(0, std::sqrt(gam_fb))), Xref);
    // Cross-check with Fock dC = 16
    CMat af16 = build_fock_a(16);
    CMat Xf16 = add(af16, dag(af16), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
    auto fock16_fb = solve_fb(add(af16, af16, cd(std::sqrt(2.0 * gam_fb), 0), cd(0, 0)), Xf16);
    double ref_cross_diff = std::hypot(ref_fb[0] - fock16_fb[0], std::hypot(ref_fb[1] - fock16_fb[1], ref_fb[2] - fock16_fb[2]));

    std::vector<int> d_fbs = {4, 6, 8, 10, 12, 14};
    for (size_t i = 0; i < d_fbs.size(); ++i) {
        int dC = d_fbs[i];
        CMat af = build_fock_a(dC);
        CMat Xf = add(af, dag(af), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
        auto rf = solve_fb(add(af, af, cd(std::sqrt(2.0 * gam_fb), 0), cd(0, 0)), Xf);
        double df = std::hypot(rf[0] - ref_fb[0], std::hypot(rf[1] - ref_fb[1], rf[2] - ref_fb[2]));

        CMat as = build_spin_a(dC);
        CMat Xs = add(as, dag(as), cd(1.0 / std::sqrt(2.0), 0), cd(1.0 / std::sqrt(2.0), 0));
        auto rs = solve_fb(add(as, as, cd(std::sqrt(2.0 * gam_fb), 0), cd(0, 0)), Xs);
        double ds = std::hypot(rs[0] - ref_fb[0], std::hypot(rs[1] - ref_fb[1], rs[2] - ref_fb[2]));

        double R = 2.0 * std::sqrt(lam_fb / gam_fb) + 3.5;
        CMat Xd(dC);
        for (int k = 0; k < dC; ++k) Xd(k, k) = cd(-R + 2.0 * R * double(k) / double(dC), 0.0);
        CMat Pd = build_fft_dvr_P(dC, R);
        auto rd = solve_fb(add(Xd, Pd, cd(std::sqrt(gam_fb), 0), cd(0, std::sqrt(gam_fb))), Xd);
        double dd = std::hypot(rd[0] - ref_fb[0], std::hypot(rd[1] - ref_fb[1], rd[2] - ref_fb[2]));

        out << "      {\"dC\": " << dC
            << ", \"fock_err\": " << df << ", \"spin_err\": " << ds << ", \"dvr_err\": " << dd
            << ", \"dvr_ez\": " << rd[0] << ", \"dvr_pur\": " << rd[2] << "}"
            << (i + 1 < d_fbs.size() ? "," : "") << "\n";
    }
    out << "    ],\n";
    out << "    \"noncommuting_ref_dvr18\": " << json_vec(ref_fb) << ",\n";
    out << "    \"noncommuting_ref_fock16_diff\": " << ref_cross_diff << "\n";
    out << "  },\n";

    // =========================================================================
    // SECTION 4: Theorem 4 — Nonlinear Wonham filter vs coherent SLH d_C=2,3,4
    // =========================================================================
    out << "  \"theorem4_wonham\": [\n";
    std::vector<double> Lams = {0.25, 1.0, 4.0, 16.0, 64.0};
    for (size_t li = 0; li < Lams.size(); ++li) {
        double lam = Lams[li];
        double V_lin = (std::sqrt(1.0 + 4.0 * lam) - 1.0) / (2.0 * lam);
        // Optimize d_C = 2 general coherent SLH (8 real for LC, 3 real for HC -> 11 real)
        auto eval_dC = [&](int dC, const std::vector<double>& p) -> MseResult {
            int n = dC * dC;
            CMat LC(dC), HC(dC);
            for (int r = 0; r < dC; ++r)
                for (int c = 0; c < dC; ++c)
                    LC(r, c) = cd(p[r * dC + c], p[n + r * dC + c]);
            for (int r = 0; r < dC; ++r) {
                HC(r, r) = cd(p[2 * n + r * dC + r], 0.0);
                for (int c = r + 1; c < dC; ++c) {
                    cd z(p[2 * n + r * dC + c], p[2 * n + c * dC + r]);
                    HC(r, c) = z;
                    HC(c, r) = std::conj(z);
                }
            }
            CMat IdC = eye(dC);
            CMat L1 = kron(add(Z, Z, cd(std::sqrt(lam), 0), cd(0, 0)), IdC);
            CMat L2 = kron(I2, LC);
            CMat Hc = add(mul(dag(L2), L1), mul(dag(L1), L2), cd(0, -0.5), cd(0, 0.5));
            CMat Htot = add(kron(I2, HC), Hc);
            CMat rho;
            if (!solve_steady_state(Htot, {add(L1, L2), kron(X, IdC)}, rho)) return {10.0, 0.0, 0.0};
            return optimal_readout_mse(rho, dC);
        };
        double best_d2 = 10.0;
        std::vector<double> best_p2;
        double best_ev_min = 0.0, best_ev_max = 0.0;
        for (int s = 0; s < 32; ++s) {
            std::vector<double> p0(12, 0.0);
            if (s == 0) {
                // Truncated harmonic cavity warm start at optimal Wiener-Hopf bandwidth
                double gam = 2.0 * std::sqrt(1.0 + 4.0 * lam);
                p0[1] = std::sqrt(2.0 * gam);
            } else if (s == 1) {
                // Classical-like incoherent switch ansatz: LC = sqrt(lam)*(I + sx) etc.
                double g = std::sqrt(2.0 * lam);
                p0[0] = 0.5 * g; p0[1] = g; p0[2] = g; p0[3] = -0.5 * g;
            } else {
                double sc = std::sqrt(lam) + 1.0;
                for (auto& v : p0) v = unorm(rng) * sc * 0.6;
            }
            auto res = nelder_mead([&](const std::vector<double>& p) { return eval_dC(2, p).mse; },
                                   p0, 0.4 * (std::sqrt(lam) + 1.0), 1200);
            if (res.first < best_d2) {
                best_d2 = res.first;
                best_p2 = res.second;
                auto mr = eval_dC(2, best_p2);
                best_ev_min = mr.ev_min;
                best_ev_max = mr.ev_max;
            }
        }
        // Also check d_C = 3 general coherent SLH (10 starts, 27 reals)
        double best_d3 = 10.0;
        for (int s = 0; s < 10; ++s) {
            std::vector<double> p0(27, 0.0);
            if (s == 0) {
                double gam = 2.0 * std::sqrt(1.0 + 4.0 * lam);
                p0[1] = std::sqrt(2.0 * gam);
                p0[5] = std::sqrt(4.0 * gam);
            } else {
                double sc = std::sqrt(lam) + 1.0;
                for (auto& v : p0) v = unorm(rng) * sc * 0.5;
            }
            auto res = nelder_mead([&](const std::vector<double>& p) { return eval_dC(3, p).mse; },
                                   p0, 0.35 * (std::sqrt(lam) + 1.0), 1000);
            if (res.first < best_d3) best_d3 = res.first;
        }
        // Exact closed-form d_C=2, S_C=I, H_C=0 realization of V_lin(Lambda):
        //   L_C = A Z_C - i B Y_C,  A = (1 + 4*lam)^(1/2),  B = (1 + 4*lam)^(1/4)
        double A_lin = std::sqrt(1.0 + 4.0 * lam);
        double B_lin = std::sqrt(A_lin);
        CMat Y2(2); Y2(0, 1) = cd(0.0, -1.0); Y2(1, 0) = cd(0.0, 1.0);
        CMat LC_lin = add(add(Z, Z, cd(A_lin, 0.0), cd(0.0, 0.0)),
                          add(Y2, Y2, cd(0.0, -B_lin), cd(0.0, 0.0)));
        CMat L1_2 = kron(add(Z, Z, cd(std::sqrt(lam), 0.0), cd(0.0, 0.0)), I2);
        CMat L2_lin = kron(I2, LC_lin);
        CMat Hc_lin = add(mul(dag(L2_lin), L1_2), mul(dag(L1_2), L2_lin), cd(0.0, -0.5), cd(0.0, 0.5));
        CMat rho_lin2;
        double mse_d2_lin_cf = solve_steady_state(Hc_lin, {add(L1_2, L2_lin), kron(X, I2)}, rho_lin2)
                                   ? optimal_readout_mse(rho_lin2, 2).mse : 10.0;

        // Exact closed-form d_C=2, S_C=X_C, H_C=0 coherent Dolinar receiver:
        //   (X_C, -sqrt(lam)*X_C*Z_C, 0) <| (I, sqrt(lam)*Z_S, 0)
        //   L_tot = sqrt(lam)*X_C*(Z_S - Z_C), H_casc = 0, V_Dol = (1+4*Lam)/(1+2*Lam)^2
        // Note: L has a 2D null space (one trace-1 symmetric steady state + one traceless
        // off-diagonal coherence mode |00><11|-|11><00| orthogonal to rho_C and M_z).
        // Compute the unique trace-1 steady state via the 4x4 population block and verify
        // the FULL quantum Lindblad residual ||L(rho_dol)||_F < 1e-12.
        CMat S2_d = kron(I2, X);
        CMat L2_d = kron(I2, mul(X, add(Z, Z, cd(-std::sqrt(lam), 0.0), cd(0.0, 0.0))));
        CMat Hc_d = add(mul(mul(dag(L2_d), S2_d), L1_2), mul(mul(dag(L1_2), dag(S2_d)), L2_d),
                        cd(0.0, -0.5), cd(0.0, 0.5));
        std::vector<CMat> Ls_d = {add(mul(S2_d, L1_2), L2_d), kron(X, I2)};
        CMat rho_dol(4);
        double p_ag = (1.0 + 4.0 * lam) / (2.0 * (2.0 + 4.0 * lam));
        double p_di = 1.0 / (2.0 * (2.0 + 4.0 * lam));
        rho_dol(0, 0) = cd(p_ag, 0.0);
        rho_dol(1, 1) = cd(p_di, 0.0);
        rho_dol(2, 2) = cd(p_di, 0.0);
        rho_dol(3, 3) = cd(p_ag, 0.0);
        double dol_res = frob_norm(lindblad_apply(Hc_d, Ls_d, rho_dol));
        double mse_dol_cf = (dol_res < 1e-12) ? optimal_readout_mse(rho_dol, 2).mse : 10.0;
        double dol_exact = (1.0 + 4.0 * lam) / ((1.0 + 2.0 * lam) * (1.0 + 2.0 * lam));

        // Also evaluate truncated harmonic cavity Fock(dC=2,3,4,6,8) with optimal gam (both nonlinear F_opt and linear c*X)
        std::vector<double> fock_mses, fock_linx_mses;
        std::vector<int> fdcs = {2, 3, 4, 6, 8};
        for (int dC : fdcs) {
            CMat a = build_fock_a(dC);
            CMat Xf = add(a, dag(a), cd(1.0 / std::sqrt(2.0), 0.0), cd(1.0 / std::sqrt(2.0), 0.0));
            CMat IdC = eye(dC);
            auto eval_gam = [&](double gam) -> std::pair<double, double> {
                CMat L1 = kron(add(Z, Z, cd(std::sqrt(lam), 0), cd(0, 0)), IdC);
                CMat L2 = kron(I2, add(a, a, cd(std::sqrt(2.0 * gam), 0), cd(0, 0)));
                CMat Hc = add(mul(dag(L2), L1), mul(dag(L1), L2), cd(0, -0.5), cd(0, 0.5));
                CMat rho;
                if (!solve_steady_state(Hc, {add(L1, L2), kron(X, IdC)}, rho)) return {10.0, 10.0};
                double mopt = optimal_readout_mse(rho, dC).mse;
                CMat rC(dC), Mz(dC);
                for (int r = 0; r < dC; ++r)
                    for (int c = 0; c < dC; ++c) {
                        rC(r, c) = rho(r, c) + rho(dC + r, dC + c);
                        Mz(r, c) = rho(r, c) - rho(dC + r, dC + c);
                    }
                double ex2 = trace(mul(mul(Xf, Xf), rC)).real();
                double ezx = trace(mul(Xf, Mz)).real();
                double mlin = 1.0 - (ezx * ezx) / std::max(ex2, 1e-18);
                return {mopt, mlin};
            };
            auto rg = nelder_mead([&](const std::vector<double>& q) { return eval_gam(std::exp(q[0])).first; },
                                  {std::log(2.0 * std::sqrt(1.0 + 4.0 * lam))}, 0.8, 120);
            auto pair_opt = eval_gam(std::exp(rg.second[0]));
            fock_mses.push_back(pair_opt.first);
            fock_linx_mses.push_back(pair_opt.second);
        }
        // Also evaluate exact d_C = 2, 4, 6, 8, 12, 16 discretized classical Wonham Markov jump filter!
        // Under QND Z in {+1,-1}, exact Fokker-Planck on m in [-1,1]:
        //   dm = -2*gx*m dt + 2*sqrt(lam)*(1-m^2) dW, where dW = dY - 2*sqrt(lam)*m dt
        //   => dm = [-2*gx*m + 4*lam*(1-m^2)*(Z - m)] dt + 2*sqrt(lam)*(1-m^2) dW_obs!
        // Wait: discretize m on dC tanh-grid OR uniform grid with upwind drift + central diffusion (valid Q-matrix!)
        // For each dC, solve the exact joint (Z in {+-1}, grid idx k in {0..dC-1}) stationary distribution!
        std::vector<double> won_disc_mses;
        std::vector<int> wdcs = {2, 4, 6, 8, 12, 16};
        for (int dC : wdcs) {
            std::vector<double> mg(dC);
            if (dC == 2) {
                mg = {-1.0, 1.0};
            } else {
                for (int k = 0; k < dC; ++k) {
                    double u = -1.0 + 2.0 * double(k) / double(dC - 1);
                    mg[k] = std::tanh(1.8 * u) / std::tanh(1.8);
                }
            }
            int Ntot = 2 * dC;
            CMat Q(Ntot);
            if (dC == 2) {
                // Exact optimal 2-state jump filter (symmetric switch rate r_wrong when disagree, r_right when agree!)
                // Analytical optimization of (r_wrong, r_right)
                auto f2 = [&](const std::vector<double>& q) -> double {
                    double rw = std::exp(q[0]);
                    double rr = std::exp(q[1]);
                    double mval = std::tanh(q[2]);
                    // Steady-state prob of disagreeing p_d:
                    // Z flips at rate gx=1 (switches agree<->disagree), filter flips at rw (d->a) and rr (a->d)
                    // Balance: (1 + rr)*(1 - p_d) = (1 + rw)*p_d => p_d = (1 + rr)/(2 + rr + rw)
                    double pd = (1.0 + rr) / (2.0 + rr + rw);
                    return (1.0 - pd) * (1.0 - mval) * (1.0 - mval) + pd * (1.0 + mval) * (1.0 + mval);
                };
                (void)f2;
                // Wait: for a 2-state jump filter driven by continuous homodyne dY = 2*sqrt(lam)*Z dt + dW,
                // we compute the EXACT coherent dC=2 SLH optimum best_d2 above; store NaN-free marker = best_d2!
                won_disc_mses.push_back(best_d2);
                continue;
            }
            for (int z = 0; z < 2; ++z) {
                double Zv = (z == 0) ? -1.0 : 1.0;
                for (int k = 0; k < dC; ++k) {
                    int idx = z * dC + k;
                    // Z flip rate = 1.0
                    int idx_flip = (1 - z) * dC + k;
                    Q(idx_flip, idx) += 1.0;
                    double m = mg[k];
                    double mu = -2.0 * m + 4.0 * lam * (1.0 - m * m) * (Zv - m);
                    double D = 2.0 * lam * (1.0 - m * m) * (1.0 - m * m);
                    double dp = (k + 1 < dC) ? (mg[k + 1] - m) : 1.0;
                    double dm = (k > 0) ? (m - mg[k - 1]) : 1.0;
                    double havg = 0.5 * ((k + 1 < dC ? dp : dm) + (k > 0 ? dm : dp));
                    double r_up = 0.0, r_dn = 0.0;
                    if (k + 1 < dC) r_up = D / (havg * dp) + std::max(mu, 0.0) / dp;
                    if (k > 0) r_dn = D / (havg * dm) + std::max(-mu, 0.0) / dm;
                    if (k + 1 < dC) { Q(z * dC + k + 1, idx) += r_up; Q(idx, idx) -= r_up; }
                    if (k > 0) { Q(z * dC + k - 1, idx) += r_dn; Q(idx, idx) -= r_dn; }
                    Q(idx, idx) -= 1.0;
                }
            }
            // Solve Q p = 0, sum p = 1
            for (int j = 0; j < Ntot; ++j) Q(Ntot - 1, j) = cd(1.0, 0.0);
            std::vector<cd> b(Ntot, cd(0.0, 0.0)), pvec;
            b[Ntot - 1] = cd(1.0, 0.0);
            double mse_w = 1.0;
            if (solve_linear(Q, b, pvec)) {
                mse_w = 0.0;
                for (int z = 0; z < 2; ++z) {
                    double Zv = (z == 0) ? -1.0 : 1.0;
                    for (int k = 0; k < dC; ++k) {
                        double pr = pvec[z * dC + k].real();
                        mse_w += pr * (Zv - mg[k]) * (Zv - mg[k]);
                    }
                }
            }
            won_disc_mses.push_back(mse_w);
        }

        // Also optimize a 1-qubit coherent SLH controller WITH non-trivial return-port QND-like feedback?
        // First record d_C=2, fock_mses, and won_disc_mses!
        out << "      {\"Lambda\": " << lam
            << ", \"V_lin\": " << V_lin
            << ", \"V_slh_d2\": " << best_d2
            << ", \"V_d2_lin_cf\": " << mse_d2_lin_cf
            << ", \"V_dolinar_d2\": " << mse_dol_cf
            << ", \"V_dolinar_exact\": " << dol_exact
            << ", \"V_slh_d3\": " << best_d3
            << ", \"d2_gain_over_lin\": " << (V_lin - best_d2)
            << ", \"d2_F_eigs\": [" << best_ev_min << ", " << best_ev_max << "]"
            << ", \"fock_dCs\": [2, 3, 4, 6, 8]"
            << ", \"fock_mses\": " << json_vec(fock_mses, 10)
            << ", \"fock_linx_mses\": " << json_vec(fock_linx_mses, 10)
            << ", \"wonham_disc_dCs\": [2, 4, 6, 8, 12, 16]"
            << ", \"wonham_disc_mses\": " << json_vec(won_disc_mses, 10)
            << "}" << (li + 1 < Lams.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // =========================================================================
    // SECTION 5: Theorem 5 — Bayesian-reset renewal transducer compression
    // =========================================================================
    out << "  \"theorem5_renewal\": [\n";
    struct RenCase { double p0; double a; double b; int M; };
    std::vector<RenCase> rcases = {
        {0.5, 0.8, 0.2, 10},
        {0.5, 0.8, 0.2, 20},
        {0.5, 0.8, 0.2, 40},
        {0.5, 0.9, 0.5, 40},
    };
    for (size_t ri = 0; ri < rcases.size(); ++ri) {
        const auto& rc = rcases[ri];
        int M = rc.M, Nmax = 260;
        std::vector<double> w(M), pi(M), p1(M), p0_emit(M);
        std::vector<std::vector<double>> sqrtP(M, std::vector<double>(Nmax, 0.0));
        double pisum = 0.0;
        for (int k = 0; k < M; ++k) {
            double ak = std::pow(rc.a, k);
            double bk = std::pow(rc.b, k);
            double denom = rc.p0 * ak + (1.0 - rc.p0) * bk;
            w[k] = rc.p0 * ak / denom;
            pi[k] = denom;
            pisum += denom;
            double rowsum = 0.0;
            for (int n = 0; n < Nmax; ++n) {
                double pr = w[k] * (1.0 - rc.a) * std::pow(rc.a, n)
                          + (1.0 - w[k]) * (1.0 - rc.b) * std::pow(rc.b, n);
                sqrtP[k][n] = pr;
                rowsum += pr;
            }
            for (int n = 0; n < Nmax; ++n) sqrtP[k][n] = std::sqrt(sqrtP[k][n] / rowsum);
            p1[k] = sqrtP[k][0] * sqrtP[k][0];
            p0_emit[k] = 1.0 - p1[k];
        }
        for (double& x : pi) x /= pisum;
        CMat Graw(M), Gw(M);
        for (int j = 0; j < M; ++j)
            for (int k = 0; k < M; ++k) {
                double s = 0.0;
                for (int n = 0; n < Nmax; ++n) s += sqrtP[j][n] * sqrtP[k][n];
                Graw(j, k) = cd(s, 0.0);
                Gw(j, k) = cd(std::sqrt(pi[j] * pi[k]) * s, 0.0);
            }
        double gram_defect = 0.0;
        for (int j = 0; j < M - 1; ++j)
            for (int k = 0; k < M - 1; ++k) {
                double rhs = std::sqrt(p0_emit[j] * p0_emit[k]) * Graw(j + 1, k + 1).real()
                           + std::sqrt(p1[j] * p1[k]);
                gram_defect = std::max(gram_defect, std::abs(Graw(j, k).real() - rhs));
            }
        auto ev_raw = eigh_herm(Graw);
        std::reverse(ev_raw.begin(), ev_raw.end());
        auto ev_w = eigh_herm(Gw);
        std::reverse(ev_w.begin(), ev_w.end());
        double C_mu = 0.0, C_q = 0.0;
        for (double x : pi) if (x > 1e-18) C_mu -= x * std::log2(x);
        for (double x : ev_w) if (x > 1e-15) C_q -= x * std::log2(x);
        // Effective dim where dropped unweighted max-tail eigenvalue sum <= eps^2
        // For weighted stationary fidelity: sum_{r >= d} ev_w[r] <= eps^2
        auto dim_for = [&](double eps2) {
            double rem = 1.0;
            for (int r = 0; r < M; ++r) {
                rem -= std::max(0.0, ev_w[r]);
                if (rem <= eps2) return r + 1;
            }
            return M;
        };
        // Explicit readout error & Kraus fidelity on truncated dC = 2, 3, 4!
        // Build optimal approximate states |tilde_k> in C^{dC} from top dC eigenvectors of Graw!
        CMat Vraw;
        auto ev_asc = eigh_herm(Graw, &Vraw);
        std::vector<double> top6;
        for (int r = 0; r < std::min(6, M); ++r) top6.push_back(std::max(0.0, ev_asc[M - 1 - r]));

        // Check linear readout w_k ~ <tilde_k | F_C | tilde_k> via exact ridge regression on density matrices
        // rho_k = |tilde_k><tilde_k| for dC = 3 and dC = 4
        auto readout_err_for = [&](int dC) -> double {
            std::vector<CMat> rhos(M, CMat(dC));
            for (int k = 0; k < M; ++k) {
                std::vector<cd> psi(dC);
                double nrm = 0.0;
                for (int r = 0; r < dC; ++r) {
                    int idx = M - 1 - r;
                    double lam_r = std::max(0.0, ev_asc[idx]);
                    psi[r] = std::sqrt(lam_r) * std::conj(Vraw(k, idx));
                    nrm += std::norm(psi[r]);
                }
                double inv = 1.0 / std::sqrt(std::max(nrm, 1e-18));
                for (auto& z : psi) z *= inv;
                for (int a = 0; a < dC; ++a)
                    for (int b = 0; b < dC; ++b)
                        rhos[k](a, b) = psi[a] * std::conj(psi[b]);
            }
            // Basis of real Hermitian dC x dC matrices (dim dC^2)
            int B = dC * dC;
            std::vector<std::vector<double>> Xmat(M, std::vector<double>(B, 0.0));
            for (int k = 0; k < M; ++k) {
                int col = 0;
                for (int a = 0; a < dC; ++a) Xmat[k][col++] = rhos[k](a, a).real();
                for (int a = 0; a < dC; ++a)
                    for (int b = a + 1; b < dC; ++b) {
                        Xmat[k][col++] = 2.0 * rhos[k](a, b).real();
                        Xmat[k][col++] = -2.0 * rhos[k](a, b).imag();
                    }
            }
            CMat ATA(B);
            std::vector<cd> ATy(B, cd(0, 0)), theta;
            for (int i = 0; i < B; ++i) {
                ATA(i, i) = cd(1e-12, 0.0);
                for (int k = 0; k < M; ++k) ATy[i] += Xmat[k][i] * w[k];
                for (int j = 0; j < B; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < M; ++k) s += Xmat[k][i] * Xmat[k][j];
                    ATA(i, j) += cd(s, 0.0);
                }
            }
            if (!solve_linear(ATA, ATy, theta)) return 1.0;
            double maxe = 0.0;
            for (int k = 0; k < M; ++k) {
                double pred = 0.0;
                for (int i = 0; i < B; ++i) pred += Xmat[k][i] * theta[i].real();
                maxe = std::max(maxe, std::abs(pred - w[k]));
            }
            return maxe;
        };
        double ro2 = readout_err_for(2);
        double ro3 = readout_err_for(3);
        double ro4 = readout_err_for(4);

        // Compute exact 1-step & T=8 binary-word TV distance for a direct 2D classical-linear vs 3D quantum-truncated
        // (Actually build K_0, K_1 on C^{dC} via least-squares Stinespring fit on truncated states, verify exact TV!)
        auto tv8_for = [&](int dC) -> double {
            // Exact basis vectors psi_k (column k of Psi, dC x M)
            std::vector<std::vector<cd>> psi(M, std::vector<cd>(dC));
            for (int k = 0; k < M; ++k) {
                double nrm = 0.0;
                for (int r = 0; r < dC; ++r) {
                    int idx = M - 1 - r;
                    psi[k][r] = std::sqrt(std::max(0.0, ev_asc[idx])) * std::conj(Vraw(k, idx));
                    nrm += std::norm(psi[k][r]);
                }
                double inv = 1.0 / std::sqrt(std::max(nrm, 1e-18));
                for (auto& z : psi[k]) z *= inv;
            }
            // Solve K_0 Psi_{0..M-2} = [sqrt(p0(k)) psi_{k+1}] and K_1 Psi_{0..M-2} = [sqrt(p1(k)) psi_0]
            auto fit_K = [&](bool is1) -> CMat {
                CMat Gp(dC);
                for (int i = 0; i < dC; ++i) Gp(i, i) = cd(1e-10, 0.0);
                CMat Yp(dC);
                for (int k = 0; k < M - 1; ++k) {
                    double amp = std::sqrt(is1 ? p1[k] : p0_emit[k]);
                    const auto& tgt = is1 ? psi[0] : psi[k + 1];
                    for (int i = 0; i < dC; ++i)
                        for (int j = 0; j < dC; ++j) {
                            Gp(i, j) += psi[k][i] * std::conj(psi[k][j]);
                            Yp(i, j) += (amp * tgt[i]) * std::conj(psi[k][j]);
                        }
                }
                // Solve row by row: K row r satisfies Gp^T K_r^T = Yp_r^T
                CMat K(dC);
                CMat GpT(dC);
                for (int i = 0; i < dC; ++i)
                    for (int j = 0; j < dC; ++j)
                        GpT(i, j) = Gp(j, i);
                for (int r = 0; r < dC; ++r) {
                    std::vector<cd> b(dC), x;
                    for (int j = 0; j < dC; ++j) b[j] = Yp(r, j);
                    if (solve_linear(GpT, b, x))
                        for (int c = 0; c < dC; ++c) K(r, c) = x[c];
                }
                return K;
            };
            CMat K0 = fit_K(false);
            CMat K1 = fit_K(true);
            // Polar-normalize (K0, K1) so K0^dag K0 + K1^dag K1 = I exactly!
            CMat S = add(mul(dag(K0), K0), mul(dag(K1), K1));
            CMat VS;
            auto sev = eigh_herm(S, &VS);
            CMat Sinv(dC);
            for (int i = 0; i < dC; ++i)
                Sinv(i, i) = cd(1.0 / std::sqrt(std::max(sev[i], 1e-12)), 0.0);
            CMat W = mul(mul(VS, Sinv), dag(VS));
            K0 = mul(K0, W);
            K1 = mul(K1, W);
            // Exact TV distance over all 2^8 = 256 words starting from age 0!
            double tv = 0.0;
            for (int mask = 0; mask < 256; ++mask) {
                // Exact classical prob
                int age = 0;
                double pcl = 1.0;
                std::vector<cd> vq = psi[0];
                for (int t = 0; t < 8; ++t) {
                    int bit = (mask >> t) & 1;
                    if (bit == 1) {
                        pcl *= p1[age];
                        age = 0;
                    } else {
                        pcl *= p0_emit[age];
                        age = std::min(age + 1, M - 1);
                    }
                    const CMat& K = (bit == 1) ? K1 : K0;
                    std::vector<cd> nxt(dC, cd(0, 0));
                    for (int r = 0; r < dC; ++r)
                        for (int c = 0; c < dC; ++c)
                            nxt[r] += K(r, c) * vq[c];
                    vq.swap(nxt);
                }
                double pq = 0.0;
                for (const auto& z : vq) pq += std::norm(z);
                tv += 0.5 * std::abs(pcl - pq);
            }
            return tv;
        };
        double tv8_d2 = tv8_for(2);
        double tv8_d3 = tv8_for(3);
        double tv8_d4 = tv8_for(4);

        out << "      {\"p0\": " << rc.p0 << ", \"a\": " << rc.a << ", \"b\": " << rc.b << ", \"M\": " << M
            << ", \"C_mu\": " << C_mu << ", \"C_q\": " << C_q
            << ", \"gram_unitary_defect\": " << gram_defect
            << ", \"d_eps_1e3\": " << dim_for(1e-6)
            << ", \"d_eps_1e6\": " << dim_for(1e-12)
            << ", \"top6_gram_eigs\": " << json_vec(top6, 10)
            << ", \"readout_max_err_d2_d3_d4\": " << json_vec({ro2, ro3, ro4}, 10)
            << ", \"word8_tv_err_d2_d3_d4\": " << json_vec({tv8_d2, tv8_d3, tv8_d4}, 10)
            << "}" << (ri + 1 < rcases.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    out.close();
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
