#include "swarm/validator.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

namespace swarm {

ValidationResult validate_schedule(const Schedule& sched, const TaskGraph& T,
                                   const ResourceGraph& R, double eps) {
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();

    if (sched.tasks.size() != n || sched.assign.size() != n) {
        return {false, "Schedule task count does not match task graph"};
    }
    if (m == 0 && n > 0) {
        return {false, "Resource graph has zero drones"};
    }

    // 1. Exactly one valid drone per task & consistent duration
    std::vector<int> seen(n, 0);
    double max_finish = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const auto& st = sched.tasks[i];
        int d = sched.assign[i];
        if (st.task_index < 0 || static_cast<size_t>(st.task_index) >= n) {
            return {false, "Out-of-range task_index in schedule"};
        }
        seen[static_cast<size_t>(st.task_index)]++;
        if (d < 0 || static_cast<size_t>(d) >= m || st.drone_id != d) {
            return {false, "Task '" + T.tasks[i].id + "' assigned to invalid or mismatched drone"};
        }
        double expected_dur = T.tasks[i].cost_ms / R.drones[static_cast<size_t>(d)].speed;
        double actual_dur = st.finish_ms - st.start_ms;
        if (st.start_ms < -eps || std::abs(actual_dur - expected_dur) > eps * 10.0) {
            std::ostringstream oss;
            oss << "Task '" << T.tasks[i].id << "' has invalid duration (" << actual_dur
                << " vs expected " << expected_dur << ")";
            return {false, oss.str()};
        }
        if (st.finish_ms > max_finish) max_finish = st.finish_ms;
    }
    for (size_t i = 0; i < n; ++i) {
        if (seen[i] != 1) {
            return {false, "Task '" + T.tasks[i].id + "' does not appear exactly once in schedule"};
        }
    }

    // 2. Precedence constraints including communication delay
    for (const auto& e : T.edges) {
        int u = e.from;
        int v = e.to;
        int du = sched.assign[static_cast<size_t>(u)];
        int dv = sched.assign[static_cast<size_t>(v)];
        double comm = R.comm_delay_ms(du, dv, e.bytes);
        double min_start = sched.tasks[static_cast<size_t>(u)].finish_ms + comm;
        if (sched.tasks[static_cast<size_t>(v)].start_ms + eps * 10.0 < min_start) {
            std::ostringstream oss;
            oss << "Precedence violation on edge '" << T.tasks[static_cast<size_t>(u)].id
                << "' -> '" << T.tasks[static_cast<size_t>(v)].id << "': start="
                << sched.tasks[static_cast<size_t>(v)].start_ms
                << " < finish(u)+comm=" << min_start;
            return {false, oss.str()};
        }
    }

    // 3. No overlap on any drone
    std::vector<std::vector<std::pair<double, double>>> intervals(m);
    for (size_t i = 0; i < n; ++i) {
        int d = sched.assign[i];
        intervals[static_cast<size_t>(d)].push_back({sched.tasks[i].start_ms, sched.tasks[i].finish_ms});
    }
    for (size_t d = 0; d < m; ++d) {
        auto& iv = intervals[d];
        std::sort(iv.begin(), iv.end());
        for (size_t k = 1; k < iv.size(); ++k) {
            if (iv[k].first + eps * 10.0 < iv[k - 1].second) {
                std::ostringstream oss;
                oss << "Overlap detected on drone " << d << ": [" << iv[k - 1].first << ", "
                    << iv[k - 1].second << "] overlaps [" << iv[k].first << ", " << iv[k].second << "]";
                return {false, oss.str()};
            }
        }
    }

    // 4. Consistent makespan
    if (std::abs(sched.predicted_makespan_ms - max_finish) > eps * 10.0) {
        return {false, "Reported makespan does not match max task finish time"};
    }

    return {true, "OK"};
}

} // namespace swarm
