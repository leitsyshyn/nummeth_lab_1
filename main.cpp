#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

struct IEquation {
    virtual ~IEquation() = default;
    virtual std::string Name() const = 0;
    virtual double f(double x)  const = 0;
    virtual double df(double x) const = 0;
    virtual double d2f(double x) const = 0;
};

struct Equation1 final : IEquation {
    std::string Name() const override { return "x^3 + 2x^2 - x - 2"; }
    double f(double x)  const override { return x*x*x + 2*x*x - x - 2; }
    double df(double x) const override { return 3*x*x + 4*x - 1; }
    double d2f(double x) const override { return 6.0*x + 4.0; }
};

struct Equation2 final : IEquation {
    std::string Name() const override { return "x^3 - 2x^2 - x + 2"; }
    double f(double x)  const override { return x*x*x - 2*x*x - x + 2; }
    double df(double x) const override { return 3*x*x - 4*x - 1; }
    double d2f(double x) const override { return 6.0*x - 4.0; }
};

struct Interval {
    double a{}, b{};
    Interval(double a_, double b_) : a(a_), b(b_) {}
    bool contains(double x) const { return a <= x && x <= b; }
};

struct Problem {
    std::string name;
    Interval interval;
    double x0{};
    Problem(std::string name_, double a_, double b_, double x0_)
        : name(std::move(name_)), interval(a_, b_), x0(x0_) {}
};

struct Iteration {
    int k{};
    double x{};
    double fx{};
    double delta{};
    Iteration(int k_, double x_, double fx_, double delta_)
        : k(k_), x(x_), fx(fx_), delta(delta_) {}
};

struct Result {
    std::string method, equation_name;
    double root{};
    double epsilon{};
    bool converged{};
    std::string comment;
    std::optional<int> apriori_iterations_count;
    std::vector<Iteration> iterations;

    Result(std::string method_, std::string eqname_, double eps)
        : method(std::move(method_)), equation_name(std::move(eqname_)),
          root(0.0), epsilon(eps), converged(false) {}
};

static void print_result(const Result& R) {
    const int wK  = 3;
    const int wX  = 18;
    const int wFx = 18;
    const int wD  = 18;

    const int sepCount = 3;
    const int rowWidth = wK + wX + wFx + wD + sepCount * 3;
    const std::string sep(rowWidth, '-');

    if (!R.comment.empty()) std::cout << R.comment << "\n";

    std::cout << std::left
              << std::setw(wK)  << "k"   << " | "
              << std::setw(wX)  << "x_k" << " | "
              << std::setw(wFx) << "f(x_k)" << " | "
              << std::setw(wD)  << "Δx"
              << "\n" << sep << "\n";

    for (const auto& s : R.iterations) {
        std::cout << std::right
                  << std::setw(wK)  << s.k << " | "
                  << std::fixed << std::setprecision(8)
                  << std::setw(wX)  << s.x   << " | "
                  << std::setw(wFx) << s.fx  << " | "
                  << std::setw(wD)  << s.delta
                  << "\n";
    }

    std::cout << sep << "\n";
    std::cout << "root ≈ " << std::fixed << std::setprecision(8) << R.root
              << ", k = " << std::defaultfloat << R.iterations.size()
              << ", status = " << (R.converged ? "converged" : "not converged") << "\n";
}

class RelaxationSolver {
public:
    Result Solve(const IEquation& eq, const Problem& p, double eps, int maxit = 1000) const {
        Result R("Relaxation", eq.Name(), eps);

        const double dfa = eq.df(p.interval.a), dfb = eq.df(p.interval.b);
        const double m1 = std::min(std::fabs(dfa), std::fabs(dfb));
        const double M1 = std::max(std::fabs(dfa), std::fabs(dfb));

        const double tau_abs = 2.0 / (M1 + m1);   
        const double q0      = (M1 - m1) / (M1 + m1);
        R.apriori_iterations_count = ComputeAprioriIterationsCount(q0, eps, p.x0, p.interval);

        double x = p.x0;
        for (int k = 1; k <= maxit; ++k) {
            const double dfx = eq.df(x);
            const double x1  = (dfx < 0.0) ? (x + tau_abs * eq.f(x)) : (x - tau_abs * eq.f(x));
            const double delta = std::fabs(x1 - x);
            R.iterations.emplace_back(k, x1, eq.f(x1), delta);
            x = x1;
            if (delta <= eps) { R.converged = true; R.root = x; break; }
        }
        if (!R.converged) R.root = R.iterations.empty()? p.x0 : R.iterations.back().x;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << "min|f'| = " << m1 << ", max|f'| = " << M1 << "\n"
            << "τ = " << tau_abs << ", q_0 = " << q0 << ", n_0 = " << R.apriori_iterations_count.value_or(-1) << "\n";

        R.comment = oss.str();
        return R;
    }

    std::optional<int> ComputeAprioriIterationsCount(double q0, double eps, double x0, const Interval& iv) const {
        if (!(q0 > 0.0 && q0 < 1.0)) return std::nullopt;
        const double d = std::max(std::abs(x0 - iv.a), std::abs(x0 - iv.b));
        if (d <= 0.0) return 0;
        const double r = std::log(d / eps) / std::log(1.0 / q0);
        int n = static_cast<int>(std::floor(r)) + 1;
        return n;
    }

};

class ModifiedNewtonSolver {
public:
    Result Solve(const IEquation& eq, const Problem& p, double eps, int maxit = 1000) const {
        Result R("Modified Newton", eq.Name(), eps);
        
        const double dfa = eq.df(p.interval.a), dfb = eq.df(p.interval.b);
        const double d2a = eq.d2f(p.interval.a), d2b = eq.d2f(p.interval.b);
        
        const double d0 = eq.df(p.x0);
        double x = p.x0;
        for (int k = 1; k <= maxit; ++k) {
            const double x1 = x - eq.f(x) / d0;
            const double delta = std::fabs(x1 - x);
            R.iterations.emplace_back(k, x1, eq.f(x1), delta);
            x = x1;
            if (delta <= eps) { R.converged = true; R.root = x; break; }
        }
        if (!R.converged) R.root = R.iterations.empty()? p.x0 : R.iterations.back().x;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << "f'(x0) = " << d0;
        R.comment = oss.str();
        return R;
    }
};

int main() {
    double eps = 1e-6;
    std::cout << "epsilon (default 1e-6): ";
    if (!(std::cin >> eps)) {
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        eps = 1e-6;
        std::cout << "Using default epsilon = " << std::scientific << std::setprecision(1) << eps << "\n";
    }

    Equation1 eq1;
    std::vector<Problem> eq1_problems = {
        {"x = -2",  -2.2, -1.8, -2.10},
        {"x = -1",  -1.2, -0.8, -1.10},
        {"x = 1",   0.8,  1.2,  1.10},
    };

    Equation2 eq2;
    std::vector<Problem> eq2_problems = {
        {"x = -1", -1.2, -0.8, -1.10},
        {"x = 1",  0.8,  1.2,  1.10},
        {"x = 2",  1.8,  2.2,  2.10},
    };

    RelaxationSolver relax;
    ModifiedNewtonSolver mnewton;

    std::cout << "\n=== " << eq1.Name() << " by Relaxation ===\n";
    for (const auto& p : eq1_problems) {
        auto res = relax.Solve(eq1, p, eps, 1000);
        std::cout << "\nFor " << p.name << "\n"
                  << "x ∈ [" << std::fixed << std::setprecision(2) << p.interval.a << ";" << p.interval.b
                  << "], x_0 = " << std::fixed << std::setprecision(2) << p.x0 << "\n";
        print_result(res);
    }

    std::cout << "\n=== " << eq2.Name() << " by Modified Newton ===\n";
    for (const auto& p : eq2_problems) {
        auto res = mnewton.Solve(eq2, p, eps, 1000);
        std::cout << "\nFor " << p.name << "\n"
                  << "x ∈ [" << std::fixed << std::setprecision(2) << p.interval.a << ";" << p.interval.b
                  << "], x_0 = " << std::fixed << std::setprecision(2) << p.x0 << "\n";
        print_result(res);
    }

    return 0;
}