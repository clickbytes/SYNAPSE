#pragma once
#include "online.hpp"
#include <cstdint>
#include <deque>
namespace memory_side {
using Vector = std::vector<float>;
using Bytes = std::uint64_t;
struct Traffic {
  Bytes local_write = 0, local_read = 0, backing_write = 0, backing_read = 0;
  Bytes to_memory = 0, to_processor = 0;
};
enum class Route { central, pinned, nearby };
class History {
  Route route;
  std::deque<online::Position> local, backing;
  void read(size_t i, online::Position &dst) {
    if (i < local.size()) {
      dst = local.at(i);
      traffic.local_read += sizeof(dst);
    } else {
      dst = backing.at(i - local.size());
      traffic.backing_read += sizeof(dst);
      if (route != Route::nearby)
        traffic.to_processor += sizeof(dst);
    }
  }

public:
  Traffic traffic;
  explicit History(Route mode) : route(mode) {}
  size_t size() const { return local.size() + backing.size(); }
  void append(const Vector &k, const Vector &v, size_t pos) {
    if (k.size() != 1024 || v.size() != 1024 || pos != size() || pos >= 40960)
      throw std::invalid_argument("append");
    bool pin = route == Route::pinned && pos < 4;
    auto &row = (pin ? local : backing).emplace_back();
    std::copy(k.begin(), k.end(), row.keys);
    std::copy(v.begin(), v.end(), row.values);
    if (pin)
      traffic.local_write += sizeof(row);
    else {
      traffic.backing_write += sizeof(row);
      traffic.to_memory += sizeof(row);
    }
  }
  Vector attend(const Vector &q, int pos) {
    if (pos < 0 || size_t(pos) >= size() || q.size() != 4096)
      throw std::invalid_argument("position");
    auto fetch = [&](int i, online::Position &dst) { read(i, dst); };
    if (route != Route::nearby)
      return online::reduce(q, pos, fetch);
    Vector request(q);
    traffic.to_memory += request.size() * sizeof(float);
    auto response = online::reduce(request, pos, fetch);
    traffic.to_processor += response.size() * sizeof(float);
    return Vector(response);
  }
};
} // namespace memory_side
