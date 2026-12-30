#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace swarm {

struct Edge {
    int id = 0;          // unique edge id (used as MPI tag in Program 2)
    int from = -1;       // predecessor task index
    int to = -1;         // successor task index
    double bytes = 0.0;  // payload size in bytes
};

struct Task {
    int index = -1;
    std::string id;
    double cost_ms = 0.0;             // base compute cost in model milliseconds
    std::vector<int> preds;           // indices into TaskGraph::edges (incoming)
    std::vector<int> succs;           // indices into TaskGraph::edges (outgoing)
};

// Task graph T = (V, E), stored contiguously for cache locality.
struct TaskGraph {
    std::string name;
    std::vector<Task> tasks;
    std::vector<Edge> edges;

    size_t num_tasks() const { return tasks.size(); }
    size_t num_edges() const { return edges.size(); }
};

struct Drone {
    int id = -1;
    std::string name;
    double speed = 1.0;  // compute speedup factor (> 0); task duration = cost_ms / speed
};

// Resource graph R: drones + directed/symmetric link parameters.
// Stored as flat contiguous matrices (src * M + dst) for cache-friendly reads.
struct ResourceGraph {
    std::vector<Drone> drones;
    std::vector<double> latency_ms;        // M x M
    std::vector<double> bandwidth_B_per_ms; // M x M (bytes per millisecond)

    size_t num_drones() const { return drones.size(); }

    double link_latency(int src, int dst) const {
        if (src == dst) return 0.0;
        return latency_ms[static_cast<size_t>(src) * drones.size() + static_cast<size_t>(dst)];
    }

    double link_bandwidth(int src, int dst) const {
        if (src == dst) return 1e18;
        return bandwidth_B_per_ms[static_cast<size_t>(src) * drones.size() + static_cast<size_t>(dst)];
    }

    double comm_delay_ms(int src, int dst, double bytes) const {
        if (src == dst || bytes <= 0.0) return 0.0;
        double bw = link_bandwidth(src, dst);
        return link_latency(src, dst) + (bw > 0.0 ? bytes / bw : 1e9);
    }

    double avg_comm_delay_ms(double bytes) const {
        const size_t m = drones.size();
        if (m <= 1 || bytes <= 0.0) return 0.0;
        double sum = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < m; ++j) {
                if (i == j) continue;
                sum += comm_delay_ms(static_cast<int>(i), static_cast<int>(j), bytes);
                ++count;
            }
        }
        return count > 0 ? sum / static_cast<double>(count) : 0.0;
    }
};

struct ScheduledTask {
    int task_index = -1;
    std::string task_id;
    int drone_id = -1;
    double start_ms = 0.0;
    double finish_ms = 0.0;
};

struct Schedule {
    std::string algorithm;
    int epoch = 0;
    double predicted_makespan_ms = 0.0;
    double scheduler_time_ms = 0.0;
    uint64_t evaluations = 0;
    int generations = 0;
    bool valid = false;
    bool fallback_to_heft = false;

    std::vector<int> assign;             // task_index -> drone_id
    std::vector<int> topo_order;         // scheduled topological order of task indices
    std::vector<ScheduledTask> tasks;    // indexed by task_index
    std::vector<std::vector<int>> drone_queues; // per-drone task indices in scheduled start order
};

struct SchedulerConfig {
    int num_threads = 4;
    int population_size = 64;
    int max_generations = 40;     // used when fixed_generations == true or as safety cap
    bool fixed_generations = false; // true -> deterministic speedup benchmark (P3); false -> anytime budget
    double budget_ms = 50.0;      // wall-clock time budget (P1, P2, B5)
    uint64_t seed = 42;           // fixed seed for reproducibility (B3)
    double mutation_rate = 0.15;
    int tournament_k = 3;
};

} // namespace swarm
