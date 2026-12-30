#include "swarm/loader.hpp"
#include "swarm/scheduler.hpp"
#include "swarm/validator.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& name) {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
        ++g_passed;
    } else {
        std::cerr << "[FAIL] " << name << "\n";
        ++g_failed;
    }
}

template <typename Fn>
void check_throws_containing(Fn&& fn, const std::string& substr, const std::string& name) {
    try {
        fn();
        check(false, name + " (did not throw)");
    } catch (const std::exception& ex) {
        std::string msg = ex.what();
        check(msg.find(substr) != std::string::npos,
              name + " (msg: " + msg + ")");
    }
}

} // namespace

int main() {
    // 1. Validation tests (duplicate IDs, unknown deps, non-positive cost, negative bytes, cycles)
    check_throws_containing([]() {
        swarm::parse_workflow_json(R"({
            "workflow": "bad_dup",
            "tasks": [
                {"id": "t1", "cost_ms": 5, "depends_on": []},
                {"id": "t1", "cost_ms": 3, "depends_on": []}
            ]
        })");
    }, "t1", "Reject duplicate task id naming offending task");

    check_throws_containing([]() {
        swarm::parse_workflow_json(R"({
            "workflow": "bad_dep",
            "tasks": [
                {"id": "t1", "cost_ms": 5, "depends_on": [{"task": "ghost", "bytes": 10}]}
            ]
        })");
    }, "ghost", "Reject unknown dependency naming offending task");

    check_throws_containing([]() {
        swarm::parse_workflow_json(R"({
            "workflow": "bad_cost",
            "tasks": [
                {"id": "zero_cost", "cost_ms": 0, "depends_on": []}
            ]
        })");
    }, "zero_cost", "Reject non-positive cost naming offending task");

    check_throws_containing([]() {
        swarm::parse_workflow_json(R"({
            "workflow": "bad_bytes",
            "tasks": [
                {"id": "a", "cost_ms": 4, "depends_on": []},
                {"id": "b", "cost_ms": 4, "depends_on": [{"task": "a", "bytes": -50}]}
            ]
        })");
    }, "b", "Reject negative edge size naming offending task");

    check_throws_containing([]() {
        swarm::parse_workflow_json(R"({
            "workflow": "bad_cycle",
            "tasks": [
                {"id": "x", "cost_ms": 4, "depends_on": [{"task": "y", "bytes": 10}]},
                {"id": "y", "cost_ms": 4, "depends_on": [{"task": "x", "bytes": 10}]}
            ]
        })");
    }, "Cycle", "Reject cyclic task graph");

    // 2. Coarsening test on linear chain
    {
        auto T = swarm::generate_synthetic_graph(swarm::GraphKind::Pipeline, 6, 7);
        for (auto& t : T.tasks) t.cost_ms = 2.0; // all tiny (< 5 ms)
        auto Tc = swarm::coarsen_task_graph(T, 5.0);
        check(Tc.num_tasks() < T.num_tasks(), "Coarsening merges tiny linear chain tasks");
    }

    // 3. Hand-checked DAG: HEFT vs Greedy vs Brute-Force optimum
    {
        auto T = swarm::parse_workflow_json(R"({
            "workflow": "tiny_check",
            "tasks": [
                {"id": "A", "cost_ms": 10, "depends_on": []},
                {"id": "B", "cost_ms": 12, "depends_on": [{"task": "A", "bytes": 20000}]},
                {"id": "C", "cost_ms": 14, "depends_on": [{"task": "A", "bytes": 20000}]},
                {"id": "D", "cost_ms": 8,  "depends_on": [{"task": "B", "bytes": 5000}, {"task": "C", "bytes": 5000}]}
            ]
        })");
        auto R = swarm::generate_swarm(3, 11);

        auto s_greedy = swarm::schedule_greedy(T, R);
        auto s_heft = swarm::schedule_heft(T, R);
        auto s_opt = swarm::schedule_bruteforce_optimum(T, R);

        swarm::SchedulerConfig cfg;
        cfg.num_threads = 2;
        cfg.population_size = 32;
        cfg.max_generations = 20;
        cfg.fixed_generations = true;
        cfg.seed = 99;
        auto s_ga = swarm::schedule_parallel_ga(T, R, cfg);

        check(swarm::validate_schedule(s_greedy, T, R).ok, "Greedy schedule satisfies B1");
        check(swarm::validate_schedule(s_heft, T, R).ok, "HEFT schedule satisfies B1");
        check(swarm::validate_schedule(s_ga, T, R).ok, "Parallel GA schedule satisfies B1");
        check(s_ga.predicted_makespan_ms <= s_heft.predicted_makespan_ms + 1e-9,
              "Parallel GA makespan <= HEFT floor (P2/B5)");
        check(s_ga.predicted_makespan_ms >= s_opt.predicted_makespan_ms - 1e-9,
              "Parallel GA makespan >= brute-force optimum");
    }

    // 4. Validator (B1) rejects corrupted schedules
    {
        auto T = swarm::generate_synthetic_graph(swarm::GraphKind::ForkJoin, 5, 42);
        auto R = swarm::generate_swarm(2, 42);
        auto s = swarm::schedule_heft(T, R);

        // Corrupt dependency timing
        auto bad_dep = s;
        bad_dep.tasks[1].start_ms = 0.0;
        bad_dep.tasks[1].finish_ms = T.tasks[1].cost_ms / R.drones[static_cast<size_t>(bad_dep.assign[1])].speed;
        check(!swarm::validate_schedule(bad_dep, T, R).ok, "Validator catches precedence violation");

        // Corrupt drone id
        auto bad_drone = s;
        bad_drone.assign[0] = 99;
        check(!swarm::validate_schedule(bad_drone, T, R).ok, "Validator catches invalid drone assignment");
    }

    // 5. Determinism check (B3): fixed-generation GA identical across 1, 2, 4 threads
    {
        auto T = swarm::generate_synthetic_graph(swarm::GraphKind::WindFarm, 30, 123);
        auto R = swarm::generate_swarm(6, 123);

        swarm::SchedulerConfig cfg;
        cfg.population_size = 32;
        cfg.max_generations = 15;
        cfg.fixed_generations = true;
        cfg.seed = 2026;

        cfg.num_threads = 1;
        auto s1 = swarm::schedule_parallel_ga(T, R, cfg);
        cfg.num_threads = 2;
        auto s2 = swarm::schedule_parallel_ga(T, R, cfg);
        cfg.num_threads = 4;
        auto s4 = swarm::schedule_parallel_ga(T, R, cfg);

        bool same_1_2 = (std::abs(s1.predicted_makespan_ms - s2.predicted_makespan_ms) < 1e-9) &&
                        (s1.assign == s2.assign);
        bool same_1_4 = (std::abs(s1.predicted_makespan_ms - s4.predicted_makespan_ms) < 1e-9) &&
                        (s1.assign == s4.assign);
        check(same_1_2 && same_1_4, "Determinism B3: fixed-gen GA identical for 1, 2, 4 threads");
    }

    // 6. Budget expiry (B5) returns valid HEFT floor immediately
    {
        auto T = swarm::generate_synthetic_graph(swarm::GraphKind::Layered, 40, 55);
        auto R = swarm::generate_swarm(8, 55);
        auto heft = swarm::schedule_heft(T, R);

        swarm::SchedulerConfig cfg;
        cfg.budget_ms = 0.0; // instant expiry
        cfg.fixed_generations = false;
        cfg.num_threads = 2;
        auto ga = swarm::schedule_parallel_ga(T, R, cfg);

        check(swarm::validate_schedule(ga, T, R).ok, "Budget expiry B5 returns valid schedule");
        check(ga.predicted_makespan_ms <= heft.predicted_makespan_ms + 1e-9,
              "Budget expiry B5 is never worse than HEFT floor");
    }

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
