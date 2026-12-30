#pragma once

#include "swarm/model.hpp"
#include <string>

namespace swarm {

struct ValidationResult {
    bool ok = false;
    std::string message;
};

// Schedule validator (B1):
// Checks:
//  1. Every task is assigned to exactly one valid drone [0, M-1].
//  2. Every precedence edge (u, v) satisfies start[v] >= finish[u] + comm_delay(d[u], d[v], bytes).
//  3. No two tasks overlap on the same drone.
//  4. Computed finish times are consistent with cost[v] / speed[d] and makespan.
ValidationResult validate_schedule(const Schedule& sched, const TaskGraph& T,
                                   const ResourceGraph& R, double eps = 1e-6);

} // namespace swarm
