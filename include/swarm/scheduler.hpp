#pragma once

#include "swarm/model.hpp"
#include <cstddef>
#include <vector>

namespace swarm {

struct BusySlot {
    double start = 0.0;
    double finish = 0.0;
};

// Thread-local scratch arrays (allocated by each OpenMP thread to avoid false sharing
// and keep working data in a single core's cache).
struct alignas(64) ThreadLocalScratch {
    std::vector<std::vector<BusySlot>> busy;
    std::vector<double> finish;
    std::vector<double> start;
    std::vector<int> indeg;
    std::vector<int> topo_order;
    std::vector<int> ready_heap;

    // Padded per-thread counters to prevent false sharing
    uint64_t eval_count = 0;
    char pad[64 - sizeof(uint64_t)]{};

    void resize_for(const TaskGraph& T, const ResourceGraph& R) {
        const size_t n = T.num_tasks();
        const size_t m = R.num_drones();
        busy.resize(m);
        for (auto& q : busy) q.reserve(n / (m > 0 ? m : 1) + 4);
        finish.assign(n, 0.0);
        start.assign(n, 0.0);
        indeg.assign(n, 0);
        topo_order.reserve(n);
        ready_heap.reserve(n);
    }
};

struct Chromosome {
    std::vector<double> priority; // per-task priority for topological ordering
    std::vector<int> assign;      // task_index -> drone_id
    double makespan = 1e30;
    bool evaluated = false;
};

// Evaluate a candidate chromosome (Pseudocode 2):
// Respects precedence + communication delay, uses insertion policy (EarliestSlot).
double evaluate_chromosome(const Chromosome& c, const TaskGraph& T,
                           const ResourceGraph& R, ThreadLocalScratch& scratch);

// Decode a chromosome into a full Schedule object.
Schedule decode_chromosome(const Chromosome& c, const TaskGraph& T,
                           const ResourceGraph& R, const std::string& algo_name);

// Serial greedy baseline (topological list scheduling with earliest finish time).
Schedule schedule_greedy(const TaskGraph& T, const ResourceGraph& R);

// Serial HEFT baseline (Topcuoglu et al., 2002) with upward rank + insertion policy.
Schedule schedule_heft(const TaskGraph& T, const ResourceGraph& R);

// Parallel OpenMP Genetic Search (Pseudocode 1, anytime with HEFT serial floor).
Schedule schedule_parallel_ga(const TaskGraph& T, const ResourceGraph& R,
                              const SchedulerConfig& cfg);

// Exact brute-force optimum check for tiny graphs (N <= 8, M <= 3) used in unit tests.
Schedule schedule_bruteforce_optimum(const TaskGraph& T, const ResourceGraph& R);

} // namespace swarm
