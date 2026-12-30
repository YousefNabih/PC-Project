#include "swarm/loader.hpp"
#include "swarm/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace swarm {

namespace {

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

} // namespace

std::vector<int> topological_sort(const TaskGraph& graph) {
    const size_t n = graph.num_tasks();
    std::vector<int> indeg(n, 0);
    for (const auto& e : graph.edges) {
        indeg[static_cast<size_t>(e.to)]++;
    }
    std::priority_queue<int, std::vector<int>, std::greater<int>> q;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) q.push(static_cast<int>(i));
    }
    std::vector<int> order;
    order.reserve(n);
    while (!q.empty()) {
        int u = q.top();
        q.pop();
        order.push_back(u);
        for (int e_idx : graph.tasks[static_cast<size_t>(u)].succs) {
            int v = graph.edges[static_cast<size_t>(e_idx)].to;
            if (--indeg[static_cast<size_t>(v)] == 0) {
                q.push(v);
            }
        }
    }
    if (order.size() != n) {
        std::string offending = "unknown";
        for (size_t i = 0; i < n; ++i) {
            if (indeg[i] > 0) {
                offending = graph.tasks[i].id;
                break;
            }
        }
        throw std::runtime_error("Cycle detected in task graph involving task '" + offending + "'");
    }
    return order;
}

void validate_task_graph(const TaskGraph& graph) {
    std::unordered_map<std::string, int> seen;
    for (size_t i = 0; i < graph.tasks.size(); ++i) {
        const auto& t = graph.tasks[i];
        if (t.id.empty()) {
            throw std::runtime_error("Task at index " + std::to_string(i) + " has an empty id");
        }
        if (seen.count(t.id)) {
            throw std::runtime_error("Duplicate task id detected: '" + t.id + "'");
        }
        seen[t.id] = static_cast<int>(i);
        if (t.cost_ms <= 0.0) {
            throw std::runtime_error("Non-positive compute cost for task '" + t.id + "'");
        }
    }
    for (const auto& e : graph.edges) {
        if (e.from < 0 || e.from >= static_cast<int>(graph.tasks.size()) ||
            e.to < 0 || e.to >= static_cast<int>(graph.tasks.size())) {
            throw std::runtime_error("Edge references out-of-range task index");
        }
        if (e.from == e.to) {
            throw std::runtime_error("Self-dependency cycle on task '" + graph.tasks[static_cast<size_t>(e.from)].id + "'");
        }
        if (e.bytes < 0.0) {
            throw std::runtime_error("Negative data size on dependency '" +
                                     graph.tasks[static_cast<size_t>(e.from)].id + "' -> '" +
                                     graph.tasks[static_cast<size_t>(e.to)].id + "'");
        }
    }
    // Check acyclicity via Kahn's algorithm
    (void)topological_sort(graph);
}

TaskGraph parse_workflow_json(const std::string& json_text) {
    json::Value root = json::parse(json_text);
    TaskGraph g;
    g.name = root.has("workflow") ? root.at("workflow").as_string("workflow") : "unnamed_workflow";
    const auto& tasks_arr = root.at("tasks").as_array("tasks");

    std::unordered_map<std::string, int> id_to_idx;
    g.tasks.reserve(tasks_arr.size());

    // First pass: register task nodes & reject duplicates / non-positive costs
    for (size_t i = 0; i < tasks_arr.size(); ++i) {
        const auto& tj = tasks_arr[i];
        Task t;
        t.index = static_cast<int>(i);
        t.id = tj.at("id").as_string("task.id");
        t.cost_ms = tj.at("cost_ms").as_number("task.cost_ms for '" + t.id + "'");

        if (id_to_idx.count(t.id)) {
            throw std::runtime_error("Duplicate task id detected: '" + t.id + "'");
        }
        if (t.cost_ms <= 0.0) {
            throw std::runtime_error("Non-positive compute cost for task '" + t.id + "'");
        }
        id_to_idx[t.id] = t.index;
        g.tasks.push_back(std::move(t));
    }

    // Second pass: register dependency edges & reject unknown deps / negative bytes
    int next_edge_id = 0;
    for (size_t i = 0; i < tasks_arr.size(); ++i) {
        const auto& tj = tasks_arr[i];
        const std::string& to_id = g.tasks[i].id;
        if (!tj.has("depends_on")) continue;
        const auto& deps = tj.at("depends_on").as_array("depends_on for '" + to_id + "'");
        for (const auto& dj : deps) {
            std::string from_id = dj.at("task").as_string("depends_on.task for '" + to_id + "'");
            auto it = id_to_idx.find(from_id);
            if (it == id_to_idx.end()) {
                throw std::runtime_error("Unknown dependency '" + from_id + "' referenced by task '" + to_id + "'");
            }
            double bytes = dj.has("bytes") ? dj.at("bytes").as_number("depends_on.bytes for '" + to_id + "'") : 0.0;
            if (bytes < 0.0) {
                throw std::runtime_error("Negative data size (" + std::to_string(bytes) +
                                         ") on dependency '" + from_id + "' -> '" + to_id + "'");
            }
            Edge e;
            e.id = next_edge_id++;
            e.from = it->second;
            e.to = static_cast<int>(i);
            e.bytes = bytes;
            g.tasks[static_cast<size_t>(e.from)].succs.push_back(e.id);
            g.tasks[static_cast<size_t>(e.to)].preds.push_back(e.id);
            g.edges.push_back(e);
        }
    }

    validate_task_graph(g);
    return g;
}

TaskGraph load_workflow_json(const std::string& path) {
    return parse_workflow_json(read_file_text(path));
}

TaskGraph coarsen_task_graph(const TaskGraph& graph, double min_cost_ms) {
    if (min_cost_ms <= 0.0 || graph.num_tasks() <= 1) return graph;

    // Simple safe linear-chain coarsening: merge v into its sole predecessor u
    // when u has exactly 1 successor (v), v has exactly 1 predecessor (u),
    // and at least one of them is smaller than min_cost_ms.
    const size_t n = graph.num_tasks();
    std::vector<int> parent(n);
    for (size_t i = 0; i < n; ++i) parent[i] = static_cast<int>(i);

    auto find_root = [&](int x) {
        while (parent[static_cast<size_t>(x)] != x) {
            parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
            x = parent[static_cast<size_t>(x)];
        }
        return x;
    };

    std::vector<double> cluster_cost(n, 0.0);
    std::vector<std::string> cluster_name(n);
    for (size_t i = 0; i < n; ++i) {
        cluster_cost[i] = graph.tasks[i].cost_ms;
        cluster_name[i] = graph.tasks[i].id;
    }

    std::vector<int> order = topological_sort(graph);
    for (int v : order) {
        const auto& tv = graph.tasks[static_cast<size_t>(v)];
        if (tv.preds.size() != 1) continue;
        int u = graph.edges[static_cast<size_t>(tv.preds[0])].from;
        const auto& tu = graph.tasks[static_cast<size_t>(u)];
        if (tu.succs.size() != 1) continue;
        int ru = find_root(u);
        int rv = find_root(v);
        if (ru == rv) continue;
        if (cluster_cost[static_cast<size_t>(ru)] < min_cost_ms ||
            cluster_cost[static_cast<size_t>(rv)] < min_cost_ms) {
            parent[static_cast<size_t>(rv)] = ru;
            cluster_cost[static_cast<size_t>(ru)] += cluster_cost[static_cast<size_t>(rv)];
            cluster_name[static_cast<size_t>(ru)] += "+" + cluster_name[static_cast<size_t>(rv)];
        }
    }

    TaskGraph out;
    out.name = graph.name + "_coarsened";
    std::unordered_map<int, int> root_to_new;
    for (size_t i = 0; i < n; ++i) {
        int r = find_root(static_cast<int>(i));
        if (!root_to_new.count(r)) {
            int idx = static_cast<int>(out.tasks.size());
            root_to_new[r] = idx;
            Task nt;
            nt.index = idx;
            nt.id = cluster_name[static_cast<size_t>(r)];
            nt.cost_ms = cluster_cost[static_cast<size_t>(r)];
            out.tasks.push_back(std::move(nt));
        }
    }

    // Aggregate inter-cluster edges
    std::map<std::pair<int, int>, double> edge_bytes;
    for (const auto& e : graph.edges) {
        int u = root_to_new[find_root(e.from)];
        int v = root_to_new[find_root(e.to)];
        if (u == v) continue;
        edge_bytes[{u, v}] += e.bytes;
    }

    int eid = 0;
    for (const auto& kv : edge_bytes) {
        Edge ne;
        ne.id = eid++;
        ne.from = kv.first.first;
        ne.to = kv.first.second;
        ne.bytes = kv.second;
        out.tasks[static_cast<size_t>(ne.from)].succs.push_back(ne.id);
        out.tasks[static_cast<size_t>(ne.to)].preds.push_back(ne.id);
        out.edges.push_back(ne);
    }

    validate_task_graph(out);
    return out;
}

TaskGraph generate_synthetic_graph(GraphKind kind, int num_tasks, uint64_t seed) {
    if (num_tasks < 1) num_tasks = 1;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> cost_dist(5.0, 28.0);
    std::uniform_real_distribution<double> byte_dist(8000.0, 45000.0);

    TaskGraph g;
    auto add_task = [&](const std::string& id, double cost) {
        Task t;
        t.index = static_cast<int>(g.tasks.size());
        t.id = id;
        t.cost_ms = cost;
        g.tasks.push_back(std::move(t));
        return static_cast<int>(g.tasks.size()) - 1;
    };
    auto add_edge = [&](int u, int v, double bytes) {
        if (u == v) return;
        for (int e_idx : g.tasks[static_cast<size_t>(u)].succs) {
            if (g.edges[static_cast<size_t>(e_idx)].to == v) return;
        }
        Edge e;
        e.id = static_cast<int>(g.edges.size());
        e.from = u;
        e.to = v;
        e.bytes = bytes;
        g.tasks[static_cast<size_t>(u)].succs.push_back(e.id);
        g.tasks[static_cast<size_t>(v)].preds.push_back(e.id);
        g.edges.push_back(e);
    };

    if (kind == GraphKind::Pipeline) {
        g.name = "synthetic_pipeline";
        for (int i = 0; i < num_tasks; ++i) {
            int idx = add_task("stage_" + std::to_string(i), cost_dist(rng));
            if (i > 0) add_edge(idx - 1, idx, byte_dist(rng));
        }
    } else if (kind == GraphKind::ForkJoin) {
        g.name = "synthetic_fork_join";
        if (num_tasks <= 2) {
            add_task("root", cost_dist(rng));
            if (num_tasks == 2) {
                add_task("join", cost_dist(rng));
                add_edge(0, 1, byte_dist(rng));
            }
        } else {
            int root = add_task("fork_root", 8.0);
            int workers = num_tasks - 2;
            for (int i = 0; i < workers; ++i) {
                int w = add_task("worker_" + std::to_string(i), cost_dist(rng));
                add_edge(root, w, byte_dist(rng));
            }
            int join = add_task("join_agg", 6.0);
            for (int i = 1; i <= workers; ++i) {
                add_edge(i, join, byte_dist(rng) * 0.5);
            }
        }
    } else if (kind == GraphKind::WindFarm) {
        g.name = "wind-farm inspection";
        int turbines = std::max(1, (num_tasks - 2) / 5);
        std::vector<int> agg_inputs;
        for (int t = 0; t < turbines && static_cast<int>(g.tasks.size()) + 4 < num_tasks; ++t) {
            std::string tp = "T" + std::to_string(t);
            int cap = add_task("capture_" + tp, 8.0 + (t % 3));
            int pre = add_task("preprocess_" + tp, 12.0 + (t % 4));
            add_edge(cap, pre, 40000.0);
            for (int b = 0; b < 3 && static_cast<int>(g.tasks.size()) + 2 < num_tasks; ++b) {
                int det = add_task("detect_" + tp + "_b" + std::to_string(b), 16.0 + cost_dist(rng) * 0.5);
                add_edge(pre, det, 25000.0);
                agg_inputs.push_back(det);
            }
        }
        while (static_cast<int>(g.tasks.size()) + 2 < num_tasks) {
            int extra = add_task("inspect_extra_" + std::to_string(g.tasks.size()), cost_dist(rng));
            if (!agg_inputs.empty()) add_edge(agg_inputs[extra % agg_inputs.size()], extra, byte_dist(rng) * 0.3);
            agg_inputs.push_back(extra);
        }
        if (static_cast<int>(g.tasks.size()) + 1 < num_tasks) {
            int agg = add_task("aggregate", 7.0);
            for (int u : agg_inputs) add_edge(u, agg, 6000.0);
            int rep = add_task("report", 3.0);
            add_edge(agg, rep, 1000.0);
        } else if (static_cast<int>(g.tasks.size()) < num_tasks) {
            int rep = add_task("report", 3.0);
            for (int u : agg_inputs) add_edge(u, rep, 1000.0);
        }
    } else {
        // Layered DAG
        g.name = "synthetic_layered";
        int width = std::max(2, static_cast<int>(std::sqrt(static_cast<double>(num_tasks))));
        std::vector<std::vector<int>> layers;
        int created = 0;
        int layer_idx = 0;
        while (created < num_tasks) {
            int cur_w = (layer_idx == 0) ? 1 : std::min(width, num_tasks - created);
            if (num_tasks - created == 1) cur_w = 1;
            std::vector<int> layer;
            for (int j = 0; j < cur_w; ++j) {
                int id = add_task("L" + std::to_string(layer_idx) + "_N" + std::to_string(j), cost_dist(rng));
                layer.push_back(id);
                ++created;
            }
            if (!layers.empty()) {
                const auto& prev = layers.back();
                std::uniform_int_distribution<size_t> pdist(0, prev.size() - 1);
                for (int v : layer) {
                    int num_parents = std::min<int>(static_cast<int>(prev.size()), 1 + static_cast<int>(rng() % 2));
                    for (int k = 0; k < num_parents; ++k) {
                        add_edge(prev[pdist(rng)], v, byte_dist(rng));
                    }
                }
            }
            layers.push_back(std::move(layer));
            ++layer_idx;
        }
    }

    validate_task_graph(g);
    return g;
}

ResourceGraph generate_swarm(int num_drones, uint64_t seed,
                             double base_latency_ms,
                             double base_bw_B_per_ms) {
    if (num_drones < 1) num_drones = 1;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> speed_dist(0.7, 1.8);
    std::uniform_real_distribution<double> lat_mult(0.7, 1.8);
    std::uniform_real_distribution<double> bw_mult(0.6, 1.5);

    ResourceGraph R;
    R.drones.reserve(static_cast<size_t>(num_drones));
    for (int i = 0; i < num_drones; ++i) {
        Drone d;
        d.id = i;
        d.name = "drone_" + std::to_string(i);
        d.speed = speed_dist(rng);
        R.drones.push_back(std::move(d));
    }

    const size_t m = static_cast<size_t>(num_drones);
    R.latency_ms.assign(m * m, 0.0);
    R.bandwidth_B_per_ms.assign(m * m, 1e18);

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = i + 1; j < m; ++j) {
            double lat = base_latency_ms * lat_mult(rng);
            double bw = base_bw_B_per_ms * bw_mult(rng);
            R.latency_ms[i * m + j] = lat;
            R.latency_ms[j * m + i] = lat;
            R.bandwidth_B_per_ms[i * m + j] = bw;
            R.bandwidth_B_per_ms[j * m + i] = bw;
        }
    }
    return R;
}

ResourceGraph load_resource_json(const std::string& path) {
    json::Value root = json::parse(read_file_text(path));
    ResourceGraph R;

    const auto& drones_arr = root.at("drones").as_array("drones");
    std::unordered_map<std::string, int> name_to_id;
    for (size_t i = 0; i < drones_arr.size(); ++i) {
        const auto& dj = drones_arr[i];
        Drone d;
        d.id = static_cast<int>(i);
        d.name = dj.at("id").as_string("drone.id");
        d.speed = dj.at("speed").as_number("drone.speed");
        if (d.speed <= 0.0) {
            throw std::runtime_error("Non-positive speed for drone '" + d.name + "'");
        }
        name_to_id[d.name] = d.id;
        R.drones.push_back(std::move(d));
    }

    const size_t m = R.drones.size();
    double def_lat = root.has("default_latency_ms") ? root.at("default_latency_ms").as_number("default_latency_ms") : 2.5;
    double def_bw = root.has("default_bandwidth_B_per_ms")
                        ? root.at("default_bandwidth_B_per_ms").as_number("default_bandwidth_B_per_ms")
                        : 25000.0;

    R.latency_ms.assign(m * m, def_lat);
    R.bandwidth_B_per_ms.assign(m * m, def_bw);
    for (size_t i = 0; i < m; ++i) {
        R.latency_ms[i * m + i] = 0.0;
        R.bandwidth_B_per_ms[i * m + i] = 1e18;
    }

    if (root.has("links")) {
        for (const auto& lj : root.at("links").as_array("links")) {
            std::string from = lj.at("from").as_string("link.from");
            std::string to = lj.at("to").as_string("link.to");
            auto it_u = name_to_id.find(from);
            auto it_v = name_to_id.find(to);
            if (it_u == name_to_id.end() || it_v == name_to_id.end()) {
                throw std::runtime_error("Link references unknown drone: '" + from + "' -> '" + to + "'");
            }
            double lat = lj.at("latency_ms").as_number("link.latency_ms");
            double bw = lj.at("bandwidth_B_per_ms").as_number("link.bandwidth_B_per_ms");
            size_t u = static_cast<size_t>(it_u->second);
            size_t v = static_cast<size_t>(it_v->second);
            R.latency_ms[u * m + v] = lat;
            R.bandwidth_B_per_ms[u * m + v] = bw;
            if (!lj.has("directed") || !lj.at("directed").bool_val) {
                R.latency_ms[v * m + u] = lat;
                R.bandwidth_B_per_ms[v * m + u] = bw;
            }
        }
    }
    return R;
}

ResourceGraph remove_drone(const ResourceGraph& R, int failed_drone_id) {
    ResourceGraph out;
    std::vector<int> keep;
    for (size_t i = 0; i < R.drones.size(); ++i) {
        if (static_cast<int>(i) == failed_drone_id) continue;
        keep.push_back(static_cast<int>(i));
        Drone d = R.drones[i];
        d.id = static_cast<int>(out.drones.size());
        out.drones.push_back(std::move(d));
    }
    const size_t m = keep.size();
    const size_t old_m = R.drones.size();
    out.latency_ms.assign(m * m, 0.0);
    out.bandwidth_B_per_ms.assign(m * m, 1e18);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
            size_t oi = static_cast<size_t>(keep[i]);
            size_t oj = static_cast<size_t>(keep[j]);
            out.latency_ms[i * m + j] = R.latency_ms[oi * old_m + oj];
            out.bandwidth_B_per_ms[i * m + j] = R.bandwidth_B_per_ms[oi * old_m + oj];
        }
    }
    return out;
}

std::string schedule_to_json(const Schedule& sched, const TaskGraph& T, const ResourceGraph& R) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n";
    oss << "  \"workflow\": \"" << json::escape_string(T.name) << "\",\n";
    oss << "  \"algorithm\": \"" << json::escape_string(sched.algorithm) << "\",\n";
    oss << "  \"epoch\": " << sched.epoch << ",\n";
    oss << "  \"predicted_makespan_ms\": " << sched.predicted_makespan_ms << ",\n";
    oss << "  \"scheduler_time_ms\": " << sched.scheduler_time_ms << ",\n";
    oss << "  \"end_to_end_ms\": " << (sched.scheduler_time_ms + sched.predicted_makespan_ms) << ",\n";
    oss << "  \"evaluations\": " << sched.evaluations << ",\n";
    oss << "  \"generations\": " << sched.generations << ",\n";
    oss << "  \"valid\": " << (sched.valid ? "true" : "false") << ",\n";
    oss << "  \"fallback_to_heft\": " << (sched.fallback_to_heft ? "true" : "false") << ",\n";
    oss << "  \"num_drones\": " << R.num_drones() << ",\n";
    oss << "  \"assignments\": [\n";
    for (size_t i = 0; i < sched.tasks.size(); ++i) {
        const auto& st = sched.tasks[i];
        oss << "    {\"task\": \"" << json::escape_string(st.task_id)
            << "\", \"drone\": " << st.drone_id
            << ", \"start_ms\": " << st.start_ms
            << ", \"finish_ms\": " << st.finish_ms << "}"
            << (i + 1 < sched.tasks.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

void save_schedule_json(const std::string& path, const Schedule& sched,
                        const TaskGraph& T, const ResourceGraph& R) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open output file: " + path);
    }
    ofs << schedule_to_json(sched, T, R);
}

} // namespace swarm
