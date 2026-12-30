#include "swarm/scheduler.hpp"
#include "swarm/loader.hpp"
#include "swarm/validator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <random>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace swarm {

namespace {

inline double wall_time_ms() {
#ifdef _OPENMP
    return omp_get_wtime() * 1000.0;
#else
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count()) *
           1e-6;
#endif
}

// Insertion policy: find earliest gap in busy[d] starting at or after ready_time that fits dur.
double earliest_slot_insert(std::vector<BusySlot>& busy, double ready_time, double dur, bool commit) {
    size_t insert_pos = busy.size();
    double candidate = ready_time;

    for (size_t i = 0; i < busy.size(); ++i) {
        if (candidate + dur <= busy[i].start + 1e-12) {
            insert_pos = i;
            break;
        }
        if (busy[i].finish > candidate) {
            candidate = busy[i].finish;
        }
    }

    if (commit) {
        busy.insert(busy.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                    BusySlot{candidate, candidate + dur});
    }
    return candidate;
}

// Deterministic per-individual RNG mix (B3: independent of OpenMP thread count).
inline uint64_t make_rng_seed(uint64_t base_seed, int gen, int individual_idx) {
    uint64_t h = base_seed ^ 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(gen) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h ^= static_cast<uint64_t>(individual_idx) * 0x94D049BB133111EBULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

// Upward rank computation for HEFT (Topcuoglu et al., 2002).
std::vector<double> compute_upward_ranks(const TaskGraph& T, const ResourceGraph& R) {
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();
    double avg_speed = 0.0;
    for (const auto& d : R.drones) avg_speed += d.speed;
    avg_speed = (m > 0) ? (avg_speed / static_cast<double>(m)) : 1.0;

    std::vector<int> topo = topological_sort(T);
    std::vector<double> rank_u(n, 0.0);

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        int u = *it;
        double avg_comp = T.tasks[static_cast<size_t>(u)].cost_ms / avg_speed;
        double max_succ = 0.0;
        for (int e_idx : T.tasks[static_cast<size_t>(u)].succs) {
            const auto& e = T.edges[static_cast<size_t>(e_idx)];
            double val = R.avg_comm_delay_ms(e.bytes) + rank_u[static_cast<size_t>(e.to)];
            if (val > max_succ) max_succ = val;
        }
        rank_u[static_cast<size_t>(u)] = avg_comp + max_succ;
    }
    return rank_u;
}

Schedule build_list_schedule(const TaskGraph& T, const ResourceGraph& R,
                             const std::vector<int>& order,
                             const std::string& algo_name) {
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();

    Schedule sched;
    sched.algorithm = algo_name;
    sched.assign.assign(n, -1);
    sched.topo_order = order;
    sched.tasks.resize(n);
    sched.drone_queues.resize(m);

    std::vector<std::vector<BusySlot>> busy(m);
    std::vector<double> finish(n, 0.0);
    double makespan = 0.0;

    for (int v : order) {
        double best_eft = std::numeric_limits<double>::max();
        double best_est = 0.0;
        int best_drone = 0;

        for (size_t d = 0; d < m; ++d) {
            double ready = 0.0;
            for (int e_idx : T.tasks[static_cast<size_t>(v)].preds) {
                const auto& e = T.edges[static_cast<size_t>(e_idx)];
                int u = e.from;
                int du = sched.assign[static_cast<size_t>(u)];
                double comm = R.comm_delay_ms(du, static_cast<int>(d), e.bytes);
                double arr = finish[static_cast<size_t>(u)] + comm;
                if (arr > ready) ready = arr;
            }
            double dur = T.tasks[static_cast<size_t>(v)].cost_ms / R.drones[d].speed;
            double est = earliest_slot_insert(busy[d], ready, dur, false);
            double eft = est + dur;
            if (eft < best_eft - 1e-12) {
                best_eft = eft;
                best_est = est;
                best_drone = static_cast<int>(d);
            }
        }

        double dur = T.tasks[static_cast<size_t>(v)].cost_ms / R.drones[static_cast<size_t>(best_drone)].speed;
        earliest_slot_insert(busy[static_cast<size_t>(best_drone)], best_est, dur, true);

        sched.assign[static_cast<size_t>(v)] = best_drone;
        finish[static_cast<size_t>(v)] = best_est + dur;
        sched.tasks[static_cast<size_t>(v)] = ScheduledTask{
            v, T.tasks[static_cast<size_t>(v)].id, best_drone, best_est, best_est + dur};
        if (best_est + dur > makespan) makespan = best_est + dur;
    }

    for (size_t d = 0; d < m; ++d) {
        std::vector<int> q;
        for (size_t i = 0; i < n; ++i) {
            if (sched.assign[i] == static_cast<int>(d)) q.push_back(static_cast<int>(i));
        }
        std::sort(q.begin(), q.end(), [&](int a, int b) {
            return sched.tasks[static_cast<size_t>(a)].start_ms <
                   sched.tasks[static_cast<size_t>(b)].start_ms;
        });
        sched.drone_queues[d] = std::move(q);
    }

    sched.predicted_makespan_ms = makespan;
    sched.valid = validate_schedule(sched, T, R).ok;
    return sched;
}

Chromosome encode_from_schedule(const Schedule& sched, const TaskGraph& T) {
    const size_t n = T.num_tasks();
    Chromosome c;
    c.priority.assign(n, 0.0);
    c.assign = sched.assign;
    for (size_t pos = 0; pos < sched.topo_order.size(); ++pos) {
        c.priority[static_cast<size_t>(sched.topo_order[pos])] = static_cast<double>(n - pos);
    }
    c.makespan = sched.predicted_makespan_ms;
    c.evaluated = true;
    return c;
}

bool better_idx(const std::vector<Chromosome>& pop, int a, int b) {
    if (a < 0) return false;
    if (b < 0) return true;
    if (pop[static_cast<size_t>(a)].makespan < pop[static_cast<size_t>(b)].makespan - 1e-12) return true;
    if (std::abs(pop[static_cast<size_t>(a)].makespan - pop[static_cast<size_t>(b)].makespan) <= 1e-12) {
        return a < b; // deterministic tie-break: lowest index wins
    }
    return false;
}

} // namespace

double evaluate_chromosome(const Chromosome& c, const TaskGraph& T,
                           const ResourceGraph& R, ThreadLocalScratch& scratch) {
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();
    if (scratch.busy.size() != m || scratch.finish.size() != n) {
        scratch.resize_for(T, R);
    }

    for (size_t d = 0; d < m; ++d) scratch.busy[d].clear();
    for (size_t i = 0; i < n; ++i) {
        scratch.indeg[i] = static_cast<int>(T.tasks[i].preds.size());
        scratch.finish[i] = 0.0;
    }

    auto cmp = [&](int a, int b) {
        double pa = c.priority[static_cast<size_t>(a)];
        double pb = c.priority[static_cast<size_t>(b)];
        if (pa != pb) return pa < pb; // max-heap by priority
        return a > b;                 // deterministic tie-break
    };

    scratch.ready_heap.clear();
    for (size_t i = 0; i < n; ++i) {
        if (scratch.indeg[i] == 0) {
            scratch.ready_heap.push_back(static_cast<int>(i));
        }
    }
    std::make_heap(scratch.ready_heap.begin(), scratch.ready_heap.end(), cmp);

    scratch.topo_order.clear();
    double makespan = 0.0;

    while (!scratch.ready_heap.empty()) {
        std::pop_heap(scratch.ready_heap.begin(), scratch.ready_heap.end(), cmp);
        int v = scratch.ready_heap.back();
        scratch.ready_heap.pop_back();
        scratch.topo_order.push_back(v);

        int d = c.assign[static_cast<size_t>(v)];
        double data_ready = 0.0;
        for (int e_idx : T.tasks[static_cast<size_t>(v)].preds) {
            const auto& e = T.edges[static_cast<size_t>(e_idx)];
            int u = e.from;
            int du = c.assign[static_cast<size_t>(u)];
            double comm = (du == d) ? 0.0 : R.comm_delay_ms(du, d, e.bytes);
            double arr = scratch.finish[static_cast<size_t>(u)] + comm;
            if (arr > data_ready) data_ready = arr;
        }

        double dur = T.tasks[static_cast<size_t>(v)].cost_ms / R.drones[static_cast<size_t>(d)].speed;
        double start = earliest_slot_insert(scratch.busy[static_cast<size_t>(d)], data_ready, dur, true);
        double fin = start + dur;
        scratch.start[static_cast<size_t>(v)] = start;
        scratch.finish[static_cast<size_t>(v)] = fin;
        if (fin > makespan) makespan = fin;

        for (int e_idx : T.tasks[static_cast<size_t>(v)].succs) {
            int w = T.edges[static_cast<size_t>(e_idx)].to;
            if (--scratch.indeg[static_cast<size_t>(w)] == 0) {
                scratch.ready_heap.push_back(w);
                std::push_heap(scratch.ready_heap.begin(), scratch.ready_heap.end(), cmp);
            }
        }
    }

    scratch.eval_count++;
    return makespan;
}

Schedule decode_chromosome(const Chromosome& c, const TaskGraph& T,
                           const ResourceGraph& R, const std::string& algo_name) {
    ThreadLocalScratch scratch;
    scratch.resize_for(T, R);
    double makespan = evaluate_chromosome(c, T, R, scratch);

    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();
    Schedule s;
    s.algorithm = algo_name;
    s.assign = c.assign;
    s.topo_order = scratch.topo_order;
    s.predicted_makespan_ms = makespan;
    s.tasks.resize(n);
    s.drone_queues.resize(m);

    for (size_t i = 0; i < n; ++i) {
        s.tasks[i] = ScheduledTask{
            static_cast<int>(i),
            T.tasks[i].id,
            s.assign[i],
            scratch.start[i],
            scratch.finish[i]};
    }
    for (size_t d = 0; d < m; ++d) {
        std::vector<int> q;
        for (size_t i = 0; i < n; ++i) {
            if (s.assign[i] == static_cast<int>(d)) q.push_back(static_cast<int>(i));
        }
        std::sort(q.begin(), q.end(), [&](int a, int b) {
            return s.tasks[static_cast<size_t>(a)].start_ms <
                   s.tasks[static_cast<size_t>(b)].start_ms;
        });
        s.drone_queues[d] = std::move(q);
    }
    s.valid = validate_schedule(s, T, R).ok;
    return s;
}

Schedule schedule_greedy(const TaskGraph& T, const ResourceGraph& R) {
    double t0 = wall_time_ms();
    std::vector<int> order = topological_sort(T);
    Schedule s = build_list_schedule(T, R, order, "greedy");
    s.scheduler_time_ms = wall_time_ms() - t0;
    s.evaluations = 1;
    s.generations = 0;
    return s;
}

Schedule schedule_heft(const TaskGraph& T, const ResourceGraph& R) {
    double t0 = wall_time_ms();
    std::vector<double> rank_u = compute_upward_ranks(T, R);
    std::vector<int> order(T.num_tasks());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (std::abs(rank_u[static_cast<size_t>(a)] - rank_u[static_cast<size_t>(b)]) > 1e-12) {
            return rank_u[static_cast<size_t>(a)] > rank_u[static_cast<size_t>(b)];
        }
        return a < b;
    });
    Schedule s = build_list_schedule(T, R, order, "heft");
    s.scheduler_time_ms = wall_time_ms() - t0;
    s.evaluations = 1;
    s.generations = 0;
    return s;
}

Schedule schedule_parallel_ga(const TaskGraph& T, const ResourceGraph& R,
                              const SchedulerConfig& cfg) {
    const double t0 = wall_time_ms();
    const double deadline = t0 + cfg.budget_ms;

    // Serial HEFT floor guarantees B1 & B5 even if budget expires immediately.
    Schedule heft_floor = schedule_heft(T, R);
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();
    if (n <= 1 || m <= 1) {
        heft_floor.algorithm = "parallel_ga";
        heft_floor.scheduler_time_ms = wall_time_ms() - t0;
        return heft_floor;
    }

    Schedule greedy_seed = schedule_greedy(T, R);
    const int pop_n = std::max(4, cfg.population_size);
    std::vector<Chromosome> pop(static_cast<size_t>(pop_n));
    std::vector<Chromosome> next_pop(static_cast<size_t>(pop_n));

    // Initialize population: HEFT, greedy, mutated HEFT, and random candidates.
    Chromosome heft_c = encode_from_schedule(heft_floor, T);
    Chromosome greedy_c = encode_from_schedule(greedy_seed, T);
    pop[0] = heft_c;
    pop[1] = greedy_c;

    for (int i = 2; i < pop_n; ++i) {
        std::mt19937_64 rng(make_rng_seed(cfg.seed, 0, i));
        std::uniform_int_distribution<int> drone_dist(0, static_cast<int>(m) - 1);
        std::uniform_real_distribution<double> prio_dist(0.0, static_cast<double>(n));

        Chromosome c;
        if (i < pop_n / 2) {
            // Mutated HEFT variant
            c = heft_c;
            c.evaluated = false;
            std::uniform_real_distribution<double> prob(0.0, 1.0);
            for (size_t k = 0; k < n; ++k) {
                if (prob(rng) < 0.25) c.assign[k] = drone_dist(rng);
                if (prob(rng) < 0.20) c.priority[k] += (prob(rng) - 0.5) * 4.0;
            }
        } else {
            // Random valid chromosome
            c.priority.resize(n);
            c.assign.resize(n);
            for (size_t k = 0; k < n; ++k) {
                c.priority[k] = prio_dist(rng);
                c.assign[k] = drone_dist(rng);
            }
            c.evaluated = false;
        }
        pop[static_cast<size_t>(i)] = std::move(c);
    }

    Chromosome global_best = heft_c;
    int gbest_idx = 0;
    int gen = 0;
    bool stop = false;
    uint64_t total_evals = 0;

    const int n_threads = std::max(1, cfg.num_threads);
#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    // Note: keep parallel region structured cleanly per Pseudocode 1.
    #pragma omp parallel num_threads(n_threads) default(none) \
        shared(pop, next_pop, T, R, cfg, deadline, global_best, gbest_idx, gen, stop, total_evals, pop_n, n, m)
    {
        ThreadLocalScratch scratch;
        scratch.resize_for(T, R);

        while (true) {
            int lbest_idx = -1;

            #pragma omp for schedule(static)
            for (int i = 0; i < pop_n; ++i) {
                if (!pop[static_cast<size_t>(i)].evaluated) {
                    pop[static_cast<size_t>(i)].makespan =
                        evaluate_chromosome(pop[static_cast<size_t>(i)], T, R, scratch);
                    pop[static_cast<size_t>(i)].evaluated = true;
                }
                if (better_idx(pop, i, lbest_idx)) {
                    lbest_idx = i;
                }
            }

            #pragma omp critical
            {
                if (lbest_idx >= 0 && better_idx(pop, lbest_idx, gbest_idx)) {
                    gbest_idx = lbest_idx;
                }
            }

            #pragma omp barrier

            #pragma omp single
            {
                if (gbest_idx >= 0 &&
                    pop[static_cast<size_t>(gbest_idx)].makespan < global_best.makespan - 1e-12) {
                    global_best = pop[static_cast<size_t>(gbest_idx)];
                }
                ++gen;
                if (cfg.fixed_generations) {
                    stop = (gen >= cfg.max_generations);
                } else {
                    stop = (gen >= cfg.max_generations) || (wall_time_ms() >= deadline);
                }
            }

            if (stop) break;

            // Breed next generation deterministically: RNG(seed, gen, i)
            #pragma omp for schedule(static)
            for (int i = 0; i < pop_n; ++i) {
                if (i == 0) {
                    next_pop[0] = global_best;
                    continue;
                }
                std::mt19937_64 rng(make_rng_seed(cfg.seed, gen, i));
                std::uniform_int_distribution<int> idx_dist(0, pop_n - 1);
                std::uniform_int_distribution<int> drone_dist(0, static_cast<int>(m) - 1);
                std::uniform_real_distribution<double> prob(0.0, 1.0);

                auto tournament_select = [&]() -> const Chromosome& {
                    int best = idx_dist(rng);
                    for (int t = 1; t < cfg.tournament_k; ++t) {
                        int cand = idx_dist(rng);
                        if (better_idx(pop, cand, best)) best = cand;
                    }
                    return pop[static_cast<size_t>(best)];
                };

                const Chromosome& p1 = tournament_select();
                const Chromosome& p2 = tournament_select();

                Chromosome child;
                child.priority.resize(n);
                child.assign.resize(n);
                for (size_t k = 0; k < n; ++k) {
                    child.assign[k] = (prob(rng) < 0.5) ? p1.assign[k] : p2.assign[k];
                    child.priority[k] = (prob(rng) < 0.5) ? p1.priority[k] : p2.priority[k];
                    if (prob(rng) < cfg.mutation_rate) {
                        child.assign[k] = drone_dist(rng);
                    }
                    if (prob(rng) < cfg.mutation_rate * 0.6) {
                        child.priority[k] += (prob(rng) - 0.5) * 4.0;
                    }
                }
                child.evaluated = false;
                next_pop[static_cast<size_t>(i)] = std::move(child);
            }

            #pragma omp single
            {
                pop.swap(next_pop);
                gbest_idx = 0;
            }
        }

        #pragma omp atomic
        total_evals += scratch.eval_count;
    }

    Schedule out = decode_chromosome(global_best, T, R, "parallel_ga");
    out.evaluations = total_evals;
    out.generations = gen;
    out.scheduler_time_ms = wall_time_ms() - t0;

    // B1 safety check: fall back to HEFT if ever invalid
    if (!validate_schedule(out, T, R).ok || out.predicted_makespan_ms > heft_floor.predicted_makespan_ms + 1e-9) {
        if (!validate_schedule(out, T, R).ok) {
            heft_floor.algorithm = "parallel_ga";
            heft_floor.fallback_to_heft = true;
            heft_floor.evaluations = total_evals;
            heft_floor.generations = gen;
            heft_floor.scheduler_time_ms = wall_time_ms() - t0;
            return heft_floor;
        }
    }
    return out;
}

Schedule schedule_bruteforce_optimum(const TaskGraph& T, const ResourceGraph& R) {
    const size_t n = T.num_tasks();
    const size_t m = R.num_drones();
    std::vector<int> topo = topological_sort(T);

    // Exhaustive search over all M^N drone assignments (for tiny graphs N <= 7, M <= 3)
    Chromosome cur;
    cur.priority.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        cur.priority[static_cast<size_t>(topo[i])] = static_cast<double>(n - i);
    }
    cur.assign.assign(n, 0);

    Chromosome best = cur;
    best.makespan = std::numeric_limits<double>::max();
    ThreadLocalScratch scratch;
    scratch.resize_for(T, R);

    uint64_t total = 1;
    for (size_t i = 0; i < n; ++i) total *= static_cast<uint64_t>(m);

    for (uint64_t mask = 0; mask < total; ++mask) {
        uint64_t tmp = mask;
        for (size_t i = 0; i < n; ++i) {
            cur.assign[i] = static_cast<int>(tmp % m);
            tmp /= m;
        }
        double ms = evaluate_chromosome(cur, T, R, scratch);
        if (ms < best.makespan - 1e-12) {
            best = cur;
            best.makespan = ms;
        }
    }
    Schedule out = decode_chromosome(best, T, R, "bruteforce_opt");
    out.evaluations = total;
    return out;
}

} // namespace swarm
