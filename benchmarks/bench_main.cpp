#include "swarm/loader.hpp"
#include "swarm/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

struct Stats {
    double mean = 0.0;
    double ci95 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
};

Stats compute_stats(std::vector<double> vals) {
    Stats st;
    if (vals.empty()) return st;
    std::sort(vals.begin(), vals.end());
    double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    st.mean = sum / static_cast<double>(vals.size());
    double sq = 0.0;
    for (double v : vals) sq += (v - st.mean) * (v - st.mean);
    double sd = vals.size() > 1 ? std::sqrt(sq / static_cast<double>(vals.size() - 1)) : 0.0;
    st.ci95 = 1.96 * sd / std::sqrt(static_cast<double>(vals.size()));
    auto pct = [&](double p) {
        double idx = p * static_cast<double>(vals.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };
    st.p95 = pct(0.95);
    st.p99 = pct(0.99);
    return st;
}

} // namespace

int main(int argc, char** argv) {
    int reps = 10;
    int max_gens = 30;
    int pop_size = 64;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
        else if (a == "--gens" && i + 1 < argc) max_gens = std::stoi(argv[++i]);
        else if (a == "--pop" && i + 1 < argc) pop_size = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint64_t>(std::stoull(argv[++i]));
    }

    std::vector<int> task_counts = {50, 100, 200};
    std::vector<int> drone_counts = {8, 16};
    std::vector<int> thread_counts = {1, 2, 4, 8};

    std::cout << "kind,N,M,algo,threads,reps,mean_ms,ci95_ms,p95_ms,p99_ms,speedup,mean_makespan_ms,evals_per_s\n";
    std::cout << std::fixed << std::setprecision(3);

    for (int N : task_counts) {
        for (int M : drone_counts) {
            auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, N, seed);
            auto R = swarm::generate_swarm(M, seed);

            // Warm-up
            (void)swarm::schedule_heft(T, R);

            // Serial Greedy
            {
                std::vector<double> times, ms;
                for (int r = 0; r < reps; ++r) {
                    auto s = swarm::schedule_greedy(T, R);
                    times.push_back(s.scheduler_time_ms);
                    ms.push_back(s.predicted_makespan_ms);
                }
                auto ts = compute_stats(times);
                auto ms_st = compute_stats(ms);
                std::cout << "windfarm," << N << "," << M << ",greedy,1," << reps << ","
                          << ts.mean << "," << ts.ci95 << "," << ts.p95 << "," << ts.p99
                          << ",1.000," << ms_st.mean << "," << (1000.0 / std::max(ts.mean, 1e-6)) << "\n";
            }

            // Serial HEFT
            {
                std::vector<double> times, ms;
                for (int r = 0; r < reps; ++r) {
                    auto s = swarm::schedule_heft(T, R);
                    times.push_back(s.scheduler_time_ms);
                    ms.push_back(s.predicted_makespan_ms);
                }
                auto ts = compute_stats(times);
                auto ms_st = compute_stats(ms);
                std::cout << "windfarm," << N << "," << M << ",heft,1," << reps << ","
                          << ts.mean << "," << ts.ci95 << "," << ts.p95 << "," << ts.p99
                          << ",1.000," << ms_st.mean << "," << (1000.0 / std::max(ts.mean, 1e-6)) << "\n";
            }

            // Parallel OpenMP GA (fixed generations isolates P3 speedup from time budget)
            double base_1t_mean = 0.0;
            for (int P : thread_counts) {
                swarm::SchedulerConfig cfg;
                cfg.num_threads = P;
                cfg.population_size = pop_size;
                cfg.max_generations = max_gens;
                cfg.fixed_generations = true;
                cfg.seed = seed;

                // Warm-up run per thread count
                (void)swarm::schedule_parallel_ga(T, R, cfg);

                std::vector<double> times, ms, eps;
                for (int r = 0; r < reps; ++r) {
                    auto s = swarm::schedule_parallel_ga(T, R, cfg);
                    times.push_back(s.scheduler_time_ms);
                    ms.push_back(s.predicted_makespan_ms);
                    eps.push_back(static_cast<double>(s.evaluations) / std::max(s.scheduler_time_ms / 1000.0, 1e-9));
                }
                auto ts = compute_stats(times);
                auto ms_st = compute_stats(ms);
                auto eps_st = compute_stats(eps);
                if (P == 1) base_1t_mean = ts.mean;
                double speedup = (base_1t_mean > 0.0 && ts.mean > 0.0) ? (base_1t_mean / ts.mean) : 1.0;

                std::cout << "windfarm," << N << "," << M << ",parallel_ga," << P << "," << reps << ","
                          << ts.mean << "," << ts.ci95 << "," << ts.p95 << "," << ts.p99
                          << "," << speedup << "," << ms_st.mean << "," << eps_st.mean << "\n";
            }
        }
    }
    return 0;
}
