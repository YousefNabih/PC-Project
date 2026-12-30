#pragma once

#include "swarm/model.hpp"
#include <string>

namespace swarm {

enum class GraphKind {
    WindFarm,
    Layered,
    ForkJoin,
    Pipeline
};

// Load task graph T from JSON file (schema from PC_Design.pdf p.5).
// Throws std::runtime_error on parse or validation error naming the offending task.
TaskGraph load_workflow_json(const std::string& path);

// Load task graph T from an in-memory JSON string.
TaskGraph parse_workflow_json(const std::string& json_text);

// Validate T: rejects duplicate IDs, unknown dependencies, non-positive costs,
// negative sizes, and cycles. Throws std::runtime_error naming the offending task.
void validate_task_graph(const TaskGraph& graph);

// Coarsen fine-grained linear chains / tiny tasks below min_cost_ms into coarser nodes.
TaskGraph coarsen_task_graph(const TaskGraph& graph, double min_cost_ms);

// Generate synthetic DAGs for benchmarking and testing (F1, F7).
TaskGraph generate_synthetic_graph(GraphKind kind, int num_tasks, uint64_t seed = 42);

// Load resource graph R from JSON file.
ResourceGraph load_resource_json(const std::string& path);

// Generate a heterogeneous drone swarm R with realistic low-bandwidth variable links (F2).
ResourceGraph generate_swarm(int num_drones, uint64_t seed = 42,
                             double base_latency_ms = 2.0,
                             double base_bw_B_per_ms = 25000.0);

// Remove a failed drone (returns a new R with remaining drones and remapped IDs).
ResourceGraph remove_drone(const ResourceGraph& R, int failed_drone_id);

// Serialize a Schedule to JSON text.
std::string schedule_to_json(const Schedule& sched, const TaskGraph& T, const ResourceGraph& R);

// Write a Schedule JSON file to disk.
void save_schedule_json(const std::string& path, const Schedule& sched,
                        const TaskGraph& T, const ResourceGraph& R);

// Topological sort using Kahn's algorithm (deterministic tie-break by task index).
std::vector<int> topological_sort(const TaskGraph& graph);

} // namespace swarm
