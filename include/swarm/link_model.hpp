#pragma once

#include "swarm/model.hpp"
#include <cmath>
#include <random>

namespace swarm {

// Abstract link model interface (F5) so a trace-driven emulator or seL4 VM
// can replace the software model behind the exact same interface (PC_Design.pdf Fig. 1).
class ILinkModel {
public:
    virtual ~ILinkModel() = default;
    virtual double delay_ms(int src_drone, int dst_drone, double bytes) const = 0;
};

// Default software link model: latency + bytes / bandwidth (with optional bounded jitter).
class SoftwareLinkModel : public ILinkModel {
public:
    explicit SoftwareLinkModel(const ResourceGraph& R,
                               double jitter_fraction = 0.0,
                               uint64_t seed = 1337)
        : R_(R), jitter_fraction_(jitter_fraction), rng_(seed) {}

    double delay_ms(int src_drone, int dst_drone, double bytes) const override {
        double base = R_.comm_delay_ms(src_drone, dst_drone, bytes);
        if (jitter_fraction_ <= 0.0 || base <= 0.0) return base;
        std::uniform_real_distribution<double> dist(1.0 - jitter_fraction_, 1.0 + jitter_fraction_);
        return base * dist(rng_);
    }

private:
    const ResourceGraph& R_;
    double jitter_fraction_;
    mutable std::mt19937_64 rng_;
};

} // namespace swarm
