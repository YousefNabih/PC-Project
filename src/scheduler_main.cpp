#include "swarm/loader.hpp"
#include "swarm/scheduler.hpp"
#include "swarm/validator.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --workflow <path>         Path to workflow.json (default: synthetic layered)\n"
              << "  --swarm <path>            Path to swarm.json (default: synthetic heterogeneous)\n"
              << "  --kind <kind>             windfarm|layered|forkjoin|pipeline (default: windfarm)\n"
              << "  --tasks <N>               Synthetic task count (default: 50)\n"
              << "  --drones <M>              Synthetic drone count (default: 8)\n"
              << "  --algo <alg>              greedy|heft|ga|all (default: all)\n"
              << "  --threads <P>             OpenMP threads (default: 4)\n"
              << "  --pop <N>                 GA population size (default: 64)\n"
              << "  --gens <G>                Max GA generations (default: 40)\n"
              << "  --fixed-gens              Use fixed generation count (deterministic P3 mode)\n"
              << "  --budget-ms <ms>          Anytime GA wall-clock budget in ms (default: 50)\n"
              << "  --coarsen-ms <ms>         Coarsen linear chains smaller than threshold (default: 0)\n"
              << "  --deadline-ms <ms>        End-to-end deadline threshold (default: 0 = disabled)\n"
              << "  --seed <S>                RNG seed (default: 42)\n"
              << "  --out <path>              Save best schedule JSON to file\n";
}

swarm::GraphKind parse_kind(const std::string& k) {
    if (k == "windfarm") return swarm::GraphKind::WindFarm;
    if (k == "layered") return swarm::GraphKind::Layered;
    if (k == "forkjoin") return swarm::GraphKind::ForkJoin;
    if (k == "pipeline") return swarm::GraphKind::Pipeline;
    throw std::runtime_error("Unknown graph kind: " + k);
}

void print_result(const swarm::Schedule& s, double deadline_ms) {
    std::cout << std::left << std::setw(13) << s.algorithm
              << " | pred_makespan=" << std::setw(8) << std::fixed << std::setprecision(2) << s.predicted_makespan_ms << " ms"
              << " | t_sched=" << std::setw(7) << std::setprecision(3) << s.scheduler_time_ms << " ms"
              << " | e2e=" << std::setw(8) << std::setprecision(2) << (s.predicted_makespan_ms + s.scheduler_time_ms) << " ms"
              << " | evals=" << std::setw(6) << s.evaluations
              << " | gens=" << std::setw(3) << s.generations
              << " | valid=" << (s.valid ? "YES" : "NO");
    if (deadline_ms > 0.0) {
        std::cout << " | deadline=" << ((s.predicted_makespan_ms + s.scheduler_time_ms <= deadline_ms) ? "MET" : "MISS");
    }
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string workflow_path;
        std::string swarm_path;
        std::string kind_str = "windfarm";
        std::string algo = "all";
        std::string out_path;
        int num_tasks = 50;
        int num_drones = 8;
        double coarsen_ms = 0.0;
        double deadline_ms = 0.0;

        swarm::SchedulerConfig cfg;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
            else if (arg == "--workflow") workflow_path = next();
            else if (arg == "--swarm") swarm_path = next();
            else if (arg == "--kind") kind_str = next();
            else if (arg == "--tasks") num_tasks = std::stoi(next());
            else if (arg == "--drones") num_drones = std::stoi(next());
            else if (arg == "--algo") algo = next();
            else if (arg == "--threads") cfg.num_threads = std::stoi(next());
            else if (arg == "--pop") cfg.population_size = std::stoi(next());
            else if (arg == "--gens") cfg.max_generations = std::stoi(next());
            else if (arg == "--fixed-gens") cfg.fixed_generations = true;
            else if (arg == "--budget-ms") cfg.budget_ms = std::stod(next());
            else if (arg == "--coarsen-ms") coarsen_ms = std::stod(next());
            else if (arg == "--deadline-ms") deadline_ms = std::stod(next());
            else if (arg == "--seed") cfg.seed = static_cast<uint64_t>(std::stoull(next()));
            else if (arg == "--out") out_path = next();
            else throw std::runtime_error("Unknown option: " + arg);
        }

        swarm::TaskGraph T = workflow_path.empty()
                                 ? swarm::generate_synthetic_graph(parse_kind(kind_str), num_tasks, cfg.seed)
                                 : swarm::load_workflow_json(workflow_path);
        if (coarsen_ms > 0.0) {
            size_t before = T.num_tasks();
            T = swarm::coarsen_task_graph(T, coarsen_ms);
            std::cout << "[F1] Coarsened task graph: " << before << " -> " << T.num_tasks() << " tasks\n";
        }

        swarm::ResourceGraph R = swarm_path.empty()
                                     ? swarm::generate_swarm(num_drones, cfg.seed)
                                     : swarm::load_resource_json(swarm_path);

        std::cout << "Workflow: " << T.name << " (" << T.num_tasks() << " tasks, " << T.num_edges()
                  << " edges) | Swarm: " << R.num_drones() << " drones | Threads: " << cfg.num_threads << "\n";

        swarm::Schedule best_out;
        bool has_best = false;

        if (algo == "greedy" || algo == "all") {
            auto s = swarm::schedule_greedy(T, R);
            print_result(s, deadline_ms);
            if (!has_best || s.predicted_makespan_ms < best_out.predicted_makespan_ms) {
                best_out = s;
                has_best = true;
            }
        }
        if (algo == "heft" || algo == "all") {
            auto s = swarm::schedule_heft(T, R);
            print_result(s, deadline_ms);
            if (!has_best || s.predicted_makespan_ms < best_out.predicted_makespan_ms) {
                best_out = s;
                has_best = true;
            }
        }
        if (algo == "ga" || algo == "all") {
            auto s = swarm::schedule_parallel_ga(T, R, cfg);
            print_result(s, deadline_ms);
            if (!has_best || s.predicted_makespan_ms < best_out.predicted_makespan_ms) {
                best_out = s;
                has_best = true;
            }
        }

        if (!out_path.empty() && has_best) {
            swarm::save_schedule_json(out_path, best_out, T, R);
            std::cout << "Saved schedule to " << out_path << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}
