// Optional Google Benchmark harness matching PC_Design.pdf Pseudocode 5.
// Build with: cmake -B build -DUSE_GBENCH=ON && cmake --build build

#include <benchmark/benchmark.h>

#include "swarm/loader.hpp"
#include "swarm/scheduler.hpp"

static constexpr int kFixedGens = 30;
static constexpr uint64_t kSeed = 42;
static constexpr int kMinReps = 10;

static void BM_ParallelSchedule(benchmark::State& st) {
    const int N = static_cast<int>(st.range(0));
    const int M = static_cast<int>(st.range(1));
    const int P = static_cast<int>(st.range(2));

    auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, N, kSeed);
    auto R = swarm::generate_swarm(M, kSeed);

    swarm::SchedulerConfig cfg;
    cfg.num_threads = P;
    cfg.population_size = 64;
    cfg.max_generations = kFixedGens;
    cfg.fixed_generations = true;
    cfg.seed = kSeed;

    double last_makespan = 0.0;
    double last_evals_per_s = 0.0;

    for (auto _ : st) {
        auto r = swarm::schedule_parallel_ga(T, R, cfg);
        benchmark::DoNotOptimize(r);
        last_makespan = r.predicted_makespan_ms;
        last_evals_per_s = static_cast<double>(r.evaluations) /
                           std::max(r.scheduler_time_ms / 1000.0, 1e-9);
    }

    st.counters["evals_per_s"] = last_evals_per_s;
    st.counters["makespan_ms"] = last_makespan;
}

static void BM_Heft(benchmark::State& st) {
    const int N = static_cast<int>(st.range(0));
    const int M = static_cast<int>(st.range(1));
    auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, N, kSeed);
    auto R = swarm::generate_swarm(M, kSeed);

    double last_makespan = 0.0;
    for (auto _ : st) {
        auto r = swarm::schedule_heft(T, R);
        benchmark::DoNotOptimize(r);
        last_makespan = r.predicted_makespan_ms;
    }
    st.counters["makespan_ms"] = last_makespan;
}

static void BM_Greedy(benchmark::State& st) {
    const int N = static_cast<int>(st.range(0));
    const int M = static_cast<int>(st.range(1));
    auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, N, kSeed);
    auto R = swarm::generate_swarm(M, kSeed);

    double last_makespan = 0.0;
    for (auto _ : st) {
        auto r = swarm::schedule_greedy(T, R);
        benchmark::DoNotOptimize(r);
        last_makespan = r.predicted_makespan_ms;
    }
    st.counters["makespan_ms"] = last_makespan;
}

static void BM_Evaluate(benchmark::State& st) {
    const int N = static_cast<int>(st.range(0));
    const int M = static_cast<int>(st.range(1));
    auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, N, kSeed);
    auto R = swarm::generate_swarm(M, kSeed);
    auto heft = swarm::schedule_heft(T, R);

    swarm::Chromosome c;
    c.priority.resize(T.num_tasks());
    c.assign = heft.assign;
    for (size_t i = 0; i < heft.topo_order.size(); ++i) {
        c.priority[static_cast<size_t>(heft.topo_order[i])] = static_cast<double>(T.num_tasks() - i);
    }

    swarm::ThreadLocalScratch scratch;
    scratch.resize_for(T, R);

    for (auto _ : st) {
        double ms = swarm::evaluate_chromosome(c, T, R, scratch);
        benchmark::DoNotOptimize(ms);
    }
}

BENCHMARK(BM_ParallelSchedule)
    ->ArgsProduct({{50, 100, 200}, {8, 16}, {1, 2, 4, 8}})
    ->UseRealTime()
    ->Repetitions(kMinReps)
    ->ReportAggregatesOnly();

BENCHMARK(BM_Heft)->ArgsProduct({{50, 100, 200}, {8, 16}})->UseRealTime();
BENCHMARK(BM_Greedy)->ArgsProduct({{50, 100, 200}, {8, 16}})->UseRealTime();
BENCHMARK(BM_Evaluate)->Args({100, 8});

BENCHMARK_MAIN();
