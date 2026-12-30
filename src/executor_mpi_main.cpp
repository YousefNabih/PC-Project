// Program 2: Graph-Shaped OpenMPI Distributed Executor (Pseudocode 3 & 4)
// Rank 0  = Coordinator (runs Program 1 OpenMP scheduler, dispatches plans via point-to-point MPI_Send)
// Ranks 1..M = Drones (every cross-drone dependency edge becomes one MPI_Isend/MPI_Irecv message)
//
// Compile with: mpicxx -std=c++17 -O3 -fopenmp -Iinclude src/loader.cpp src/validator.cpp src/scheduler.cpp src/executor_mpi_main.cpp -o executor
// Run with:     mpirun -np 9 ./executor --tasks 50 --drones 8 --algo ga --time-scale 0.005

#include "swarm/link_model.hpp"
#include "swarm/loader.hpp"
#include "swarm/scheduler.hpp"
#include "swarm/validator.hpp"

#include <mpi.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define MPI_CHECK(call)                                                                           \
    do {                                                                                          \
        int _err = (call);                                                                        \
        if (_err != MPI_SUCCESS) {                                                                \
            char _err_str[MPI_MAX_ERROR_STRING];                                                  \
            int _err_len = 0;                                                                     \
            MPI_Error_string(_err, _err_str, &_err_len);                                          \
            std::cerr << "[rank=" << g_rank << " tid=0] MPI error: " << _err_str << "\n";         \
            MPI_Abort(MPI_COMM_WORLD, _err);                                                      \
        }                                                                                         \
    } while (0)

namespace {

int g_rank = 0;

constexpr int TAG_PLAN_HEADER = 100001;
constexpr int TAG_PLAN_TASKS  = 100002;
constexpr int TAG_PLAN_EDGES  = 100003;
constexpr int TAG_REPORT      = 100004;
constexpr int TAG_PING        = 100005;
constexpr int TAG_PONG        = 100006;

struct PlanHeader {
    int epoch;
    int drone_id;
    int num_my_tasks;
    int num_in_edges;
    int num_out_edges;
    double drone_speed;
    double time_scale;
    double jitter_fraction;
};

struct TaskMsg {
    int task_index;
    double cost_ms;
    double scheduled_start_ms;
    double scheduled_finish_ms;
};

struct EdgeMsg {
    int edge_id;
    int task_index;     // local task consuming (in) or producing (out) this edge
    int peer_rank;      // MPI rank of the other drone
    double bytes;
    double link_lat_ms;
    double link_bw_B_per_ms;
};

struct TaskReport {
    int task_index;
    int drone_id;
    double start_ms;
    double finish_ms;
};

void sleep_ms(double ms) {
    if (ms <= 0.0) return;
    auto dur = std::chrono::duration<double, std::milli>(ms);
    std::this_thread::sleep_for(dur);
}

swarm::GraphKind parse_kind(const std::string& k) {
    if (k == "windfarm") return swarm::GraphKind::WindFarm;
    if (k == "layered") return swarm::GraphKind::Layered;
    if (k == "forkjoin") return swarm::GraphKind::ForkJoin;
    if (k == "pipeline") return swarm::GraphKind::Pipeline;
    throw std::runtime_error("Unknown graph kind: " + k);
}

} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int world_size = 1;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &g_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));

    if (provided < MPI_THREAD_FUNNELED && g_rank == 0) {
        std::cerr << "[rank=0] Warning: MPI provided threading level below MPI_THREAD_FUNNELED\n";
    }

    // Parse CLI flags on every rank
    std::string workflow_path;
    std::string swarm_path;
    std::string kind_str = "windfarm";
    std::string algo = "ga";
    int num_tasks = 50;
    int num_drones_arg = world_size - 1;
    int omp_threads = 4;
    int pop_size = 64;
    int max_gens = 40;
    double budget_ms = 50.0;
    double deadline_ms = 0.0;
    double time_scale = 0.005; // 1 model ms = 5 us wall sleep (fast realistic demo)
    double jitter_frac = 0.0;
    double coarsen_ms = 0.0;
    bool fixed_gens = false;
    bool use_dist_graph = false;
    bool simulate_fail_check = false;
    uint64_t seed = 42;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--workflow") workflow_path = next();
            else if (arg == "--swarm") swarm_path = next();
            else if (arg == "--kind") kind_str = next();
            else if (arg == "--tasks") num_tasks = std::stoi(next());
            else if (arg == "--drones") num_drones_arg = std::stoi(next());
            else if (arg == "--algo") algo = next();
            else if (arg == "--threads") omp_threads = std::stoi(next());
            else if (arg == "--pop") pop_size = std::stoi(next());
            else if (arg == "--gens") max_gens = std::stoi(next());
            else if (arg == "--fixed-gens") fixed_gens = true;
            else if (arg == "--budget-ms") budget_ms = std::stod(next());
            else if (arg == "--deadline-ms") deadline_ms = std::stod(next());
            else if (arg == "--time-scale") time_scale = std::stod(next());
            else if (arg == "--jitter") jitter_frac = std::stod(next());
            else if (arg == "--coarsen-ms") coarsen_ms = std::stod(next());
            else if (arg == "--use-dist-graph") use_dist_graph = true;
            else if (arg == "--ping-check") simulate_fail_check = true;
            else if (arg == "--seed") seed = static_cast<uint64_t>(std::stoull(next()));
        }
    } catch (const std::exception& ex) {
        if (g_rank == 0) std::cerr << "[rank=0] CLI error: " << ex.what() << "\n";
        MPI_Finalize();
        return 1;
    }

    if (world_size < 2) {
        if (g_rank == 0) {
            std::cerr << "[rank=0] Error: executor requires at least 2 MPI ranks (1 coordinator + >=1 drones).\n"
                      << "Example: mpirun -np 5 ./executor --drones 4\n";
        }
        MPI_Finalize();
        return 1;
    }

    const int num_drones = world_size - 1;
    if (g_rank == 0 && num_drones_arg != num_drones) {
        std::cout << "[rank=0] Note: using " << num_drones << " drone ranks from MPI world_size=" << world_size << "\n";
    }

    swarm::Schedule sched;
    double predicted_makespan = 0.0;
    double t_sched_ms = 0.0;
    size_t total_tasks = 0;

    if (g_rank == 0) {
        try {
            swarm::TaskGraph T = workflow_path.empty()
                                     ? swarm::generate_synthetic_graph(parse_kind(kind_str), num_tasks, seed)
                                     : swarm::load_workflow_json(workflow_path);
            if (coarsen_ms > 0.0) T = swarm::coarsen_task_graph(T, coarsen_ms);

            swarm::ResourceGraph R = swarm_path.empty()
                                         ? swarm::generate_swarm(num_drones, seed)
                                         : swarm::load_resource_json(swarm_path);
            if (static_cast<int>(R.num_drones()) != num_drones) {
                throw std::runtime_error("Swarm JSON drone count (" + std::to_string(R.num_drones()) +
                                         ") must match MPI drone ranks (" + std::to_string(num_drones) + ")");
            }

            swarm::SchedulerConfig cfg;
            cfg.num_threads = omp_threads;
            cfg.population_size = pop_size;
            cfg.max_generations = max_gens;
            cfg.fixed_generations = fixed_gens;
            cfg.budget_ms = budget_ms;
            cfg.seed = seed;

            if (algo == "greedy") sched = swarm::schedule_greedy(T, R);
            else if (algo == "heft") sched = swarm::schedule_heft(T, R);
            else sched = swarm::schedule_parallel_ga(T, R, cfg);

            auto vr = swarm::validate_schedule(sched, T, R);
            if (!vr.ok) {
                std::cerr << "[rank=0] Validator rejected schedule (" << vr.message << "), falling back to HEFT.\n";
                sched = swarm::schedule_heft(T, R);
            }

            predicted_makespan = sched.predicted_makespan_ms;
            t_sched_ms = sched.scheduler_time_ms;
            total_tasks = T.num_tasks();

            // Dispatch plan to each drone rank using point-to-point MPI_Send (NO MPI_Bcast per Design p.6)
            for (int d = 0; d < num_drones; ++d) {
                int dst_rank = d + 1;
                const auto& q = sched.drone_queues[static_cast<size_t>(d)];

                std::vector<TaskMsg> tmsgs;
                std::vector<EdgeMsg> in_edges;
                std::vector<EdgeMsg> out_edges;

                for (int tidx : q) {
                    const auto& t = T.tasks[static_cast<size_t>(tidx)];
                    const auto& st = sched.tasks[static_cast<size_t>(tidx)];
                    tmsgs.push_back(TaskMsg{tidx, t.cost_ms, st.start_ms, st.finish_ms});

                    for (int e_idx : t.preds) {
                        const auto& e = T.edges[static_cast<size_t>(e_idx)];
                        int du = sched.assign[static_cast<size_t>(e.from)];
                        if (du != d) {
                            in_edges.push_back(EdgeMsg{
                                e.id, tidx, du + 1, e.bytes,
                                R.link_latency(du, d), R.link_bandwidth(du, d)});
                        }
                    }
                    for (int e_idx : t.succs) {
                        const auto& e = T.edges[static_cast<size_t>(e_idx)];
                        int dw = sched.assign[static_cast<size_t>(e.to)];
                        if (dw != d) {
                            out_edges.push_back(EdgeMsg{
                                e.id, tidx, dw + 1, e.bytes,
                                R.link_latency(d, dw), R.link_bandwidth(d, dw)});
                        }
                    }
                }

                PlanHeader hdr{
                    sched.epoch,
                    d,
                    static_cast<int>(tmsgs.size()),
                    static_cast<int>(in_edges.size()),
                    static_cast<int>(out_edges.size()),
                    R.drones[static_cast<size_t>(d)].speed,
                    time_scale,
                    jitter_frac};

                MPI_CHECK(MPI_Send(&hdr, sizeof(PlanHeader), MPI_BYTE, dst_rank, TAG_PLAN_HEADER, MPI_COMM_WORLD));
                if (!tmsgs.empty()) {
                    MPI_CHECK(MPI_Send(tmsgs.data(), static_cast<int>(tmsgs.size() * sizeof(TaskMsg)),
                                       MPI_BYTE, dst_rank, TAG_PLAN_TASKS, MPI_COMM_WORLD));
                }
                if (!in_edges.empty()) {
                    MPI_CHECK(MPI_Send(in_edges.data(), static_cast<int>(in_edges.size() * sizeof(EdgeMsg)),
                                       MPI_BYTE, dst_rank, TAG_PLAN_EDGES, MPI_COMM_WORLD));
                }
                if (!out_edges.empty()) {
                    MPI_CHECK(MPI_Send(out_edges.data(), static_cast<int>(out_edges.size() * sizeof(EdgeMsg)),
                                       MPI_BYTE, dst_rank, TAG_PLAN_EDGES + 10, MPI_COMM_WORLD));
                }
            }
        } catch (const std::exception& ex) {
            std::cerr << "[rank=0] Setup error: " << ex.what() << "\n";
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
    }

    // Drone ranks receive their point-to-point plan
    PlanHeader hdr{};
    std::vector<TaskMsg> my_tasks;
    std::vector<EdgeMsg> my_in_edges;
    std::vector<EdgeMsg> my_out_edges;

    if (g_rank > 0) {
        MPI_CHECK(MPI_Recv(&hdr, sizeof(PlanHeader), MPI_BYTE, 0, TAG_PLAN_HEADER,
                           MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        my_tasks.resize(static_cast<size_t>(hdr.num_my_tasks));
        my_in_edges.resize(static_cast<size_t>(hdr.num_in_edges));
        my_out_edges.resize(static_cast<size_t>(hdr.num_out_edges));
        if (!my_tasks.empty()) {
            MPI_CHECK(MPI_Recv(my_tasks.data(), static_cast<int>(my_tasks.size() * sizeof(TaskMsg)),
                               MPI_BYTE, 0, TAG_PLAN_TASKS, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        }
        if (!my_in_edges.empty()) {
            MPI_CHECK(MPI_Recv(my_in_edges.data(), static_cast<int>(my_in_edges.size() * sizeof(EdgeMsg)),
                               MPI_BYTE, 0, TAG_PLAN_EDGES, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        }
        if (!my_out_edges.empty()) {
            MPI_CHECK(MPI_Recv(my_out_edges.data(), static_cast<int>(my_out_edges.size() * sizeof(EdgeMsg)),
                               MPI_BYTE, 0, TAG_PLAN_EDGES + 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        }
    }

    // Optional distributed graph topology declaration (Design doc p.6)
    MPI_Comm graph_comm = MPI_COMM_NULL;
    if (use_dist_graph) {
        std::vector<int> sources, destinations;
        if (g_rank > 0) {
            for (const auto& e : my_in_edges) sources.push_back(e.peer_rank);
            for (const auto& e : my_out_edges) destinations.push_back(e.peer_rank);
            std::sort(sources.begin(), sources.end());
            sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
            std::sort(destinations.begin(), destinations.end());
            destinations.erase(std::unique(destinations.begin(), destinations.end()), destinations.end());
        }
        MPI_CHECK(MPI_Dist_graph_create_adjacent(
            MPI_COMM_WORLD,
            static_cast<int>(sources.size()), sources.empty() ? nullptr : sources.data(), MPI_UNWEIGHTED,
            static_cast<int>(destinations.size()), destinations.empty() ? nullptr : destinations.data(), MPI_UNWEIGHTED,
            MPI_INFO_NULL, 0, &graph_comm));
    }

    // Optional PING/PONG liveness check hook (Iteration 2 / B2 preview)
    if (simulate_fail_check) {
        if (g_rank == 0) {
            int ping = 1, pong = 0;
            for (int r = 1; r < world_size; ++r) {
                MPI_CHECK(MPI_Send(&ping, 1, MPI_INT, r, TAG_PING, MPI_COMM_WORLD));
                MPI_CHECK(MPI_Recv(&pong, 1, MPI_INT, r, TAG_PONG, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            }
        } else {
            int ping = 0;
            MPI_CHECK(MPI_Recv(&ping, 1, MPI_INT, 0, TAG_PING, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            MPI_CHECK(MPI_Send(&ping, 1, MPI_INT, 0, TAG_PONG, MPI_COMM_WORLD));
        }
    }

    // Synchronize all ranks before timing execution with MPI_Wtime
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double t0 = MPI_Wtime();

    std::vector<TaskReport> reports;
    if (g_rank > 0) {
        reports.reserve(my_tasks.size());
        std::vector<MPI_Request> send_reqs;
        std::vector<double> send_payloads;
        send_payloads.reserve(my_out_edges.size() + 1);

        // Execute tasks in scheduled order (graph-shaped data-driven messaging)
        for (const auto& t : my_tasks) {
            // Post non-blocking MPI_Irecv for every cross-drone predecessor edge
            std::vector<MPI_Request> recv_reqs;
            std::vector<double> recv_bufs;
            for (const auto& e : my_in_edges) {
                if (e.task_index == t.task_index) recv_bufs.push_back(0.0);
            }
            size_t ridx = 0;
            for (const auto& e : my_in_edges) {
                if (e.task_index != t.task_index) continue;
                MPI_Request req;
                MPI_CHECK(MPI_Irecv(&recv_bufs[ridx], 1, MPI_DOUBLE, e.peer_rank,
                                    e.edge_id, MPI_COMM_WORLD, &req));
                recv_reqs.push_back(req);
                ++ridx;
            }
            if (!recv_reqs.empty()) {
                MPI_CHECK(MPI_Waitall(static_cast<int>(recv_reqs.size()), recv_reqs.data(), MPI_STATUSES_IGNORE));
            }

            double t_start_model = (MPI_Wtime() - t0) * 1000.0 / hdr.time_scale;
            // Emulate compute work scaled by time_scale
            double comp_ms = (t.cost_ms / hdr.drone_speed) * hdr.time_scale;
            sleep_ms(comp_ms);
            double t_finish_model = (MPI_Wtime() - t0) * 1000.0 / hdr.time_scale;

            reports.push_back(TaskReport{t.task_index, hdr.drone_id, t_start_model, t_finish_model});

            // Send outputs along every cross-drone successor edge after applying link model delay
            for (const auto& e : my_out_edges) {
                if (e.task_index != t.task_index) continue;
                double link_delay = (e.link_lat_ms + (e.link_bw_B_per_ms > 0.0 ? e.bytes / e.link_bw_B_per_ms : 0.0));
                sleep_ms(link_delay * hdr.time_scale);
                send_payloads.push_back(t_finish_model);
                MPI_Request req;
                MPI_CHECK(MPI_Isend(&send_payloads.back(), 1, MPI_DOUBLE, e.peer_rank,
                                    e.edge_id, MPI_COMM_WORLD, &req));
                send_reqs.push_back(req);
            }
        }

        if (!send_reqs.empty()) {
            MPI_CHECK(MPI_Waitall(static_cast<int>(send_reqs.size()), send_reqs.data(), MPI_STATUSES_IGNORE));
        }
    }

    double t1 = MPI_Wtime();
    double local_elapsed_s = (g_rank == 0) ? 0.0 : (t1 - t0);
    double max_elapsed_s = 0.0;
    MPI_CHECK(MPI_Reduce(&local_elapsed_s, &max_elapsed_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));

    // Point-to-point reports back to coordinator (rank 0)
    if (g_rank > 0) {
        if (!reports.empty()) {
            MPI_CHECK(MPI_Send(reports.data(), static_cast<int>(reports.size() * sizeof(TaskReport)),
                               MPI_BYTE, 0, TAG_REPORT, MPI_COMM_WORLD));
        }
    } else {
        size_t collected = 0;
        std::vector<TaskReport> recv_reports(total_tasks);
        for (int d = 0; d < num_drones; ++d) {
            int expected = static_cast<int>(sched.drone_queues[static_cast<size_t>(d)].size());
            if (expected == 0) continue;
            MPI_CHECK(MPI_Recv(recv_reports.data() + collected,
                               expected * static_cast<int>(sizeof(TaskReport)),
                               MPI_BYTE, d + 1, TAG_REPORT, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            collected += static_cast<size_t>(expected);
        }

        double wall_makespan_ms = (max_elapsed_s * 1000.0) / time_scale;
        double overhead_ms = wall_makespan_ms - predicted_makespan;
        double e2e_ms = t_sched_ms + wall_makespan_ms;
        double rel_err = (predicted_makespan > 0.0)
                             ? std::abs(wall_makespan_ms - predicted_makespan) / predicted_makespan
                             : 0.0;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "=== OpenMPI Executor Summary ===\n";
        std::cout << "Algorithm          : " << algo << "\n";
        std::cout << "Tasks / Drones     : " << total_tasks << " / " << num_drones << "\n";
        std::cout << "Scheduler time     : " << t_sched_ms << " ms (omp_get_wtime)\n";
        std::cout << "Predicted makespan : " << predicted_makespan << " ms\n";
        std::cout << "Measured makespan  : " << wall_makespan_ms << " ms (MPI_Wtime, time_scale=" << time_scale << ")\n";
        std::cout << "MPI/runtime ovh    : " << overhead_ms << " ms\n";
        std::cout << "Cost-model error   : " << (rel_err * 100.0) << " %\n";
        std::cout << "End-to-end (P5)    : " << e2e_ms << " ms\n";
        if (deadline_ms > 0.0) {
            std::cout << "Deadline (" << deadline_ms << " ms): "
                      << (e2e_ms <= deadline_ms ? "MET" : "MISSED") << "\n";
        }
        std::cout << "Reports collected  : " << collected << " / " << total_tasks << "\n";
    }

    if (graph_comm != MPI_COMM_NULL) MPI_Comm_free(&graph_comm);
    MPI_Finalize();
    return 0;
}
