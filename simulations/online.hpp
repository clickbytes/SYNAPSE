#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace online {
struct Head {
  double sum[128]{};
  double peak = -std::numeric_limits<double>::infinity(), den = 0;
  void add(const float *q, const float *k, const float *v) {
    double score = 0;
    for (int j = 0; j < 128; j++)
      score += double(q[j]) * k[j];
    score /= std::sqrt(128.);
    double next = std::max(score, peak);
    double scale = std::exp(peak - next), w = std::exp(score - next);
    for (int j = 0; j < 128; j++)
      sum[j] = scale * sum[j] + w * v[j];
    den = scale * den + w;
    peak = next;
  }
};
struct Position {
  float keys[1024], values[1024];
};
constexpr int chunk = 4;
static_assert(sizeof(Head) == 1040 && sizeof(Position) == 8192);
template <class Read>
std::vector<float> reduce(const std::vector<float> &q, int pos, Read read) {
  if (q.size() != 4096 || pos < 0 || pos >= 40960)
    throw std::invalid_argument("attention shape");
  std::array<Head, 32> heads{};
  std::array<Position, chunk> stage;
  for (int start = 0; start <= pos; start += chunk) {
    int n = std::min(chunk, pos - start + 1);
    for (int i = 0; i < n; ++i)
      read(start + i, stage[i]);
    for (int i = 0; i < n; ++i)
      for (int h = 0; h < 32; ++h) {
        int offset = h / 4 * 128;
        heads[h].add(q.data() + 128 * h, stage[i].keys + offset,
                     stage[i].values + offset);
      }
  }
  std::vector<float> y(4096);
  for (int h = 0; h < 32; h++)
    for (int j = 0; j < 128; j++)
      y[h * 128 + j] = heads[h].sum[j] / heads[h].den;
  return y;
}
template <class History>
std::vector<float> attend(const std::vector<float> &q, const History &c,
                          int pos) {
  if (pos < 0 || q.size() != 4096 || c.keys.size() <= size_t(pos) ||
      c.values.size() != c.keys.size())
    throw std::invalid_argument("attention shape");
  return reduce(q, pos, [&](int i, Position &dst) {
    const auto &k = c.keys[i];
    const auto &v = c.values[i];
    if (k.size() != 1024 || v.size() != 1024)
      throw std::invalid_argument("KV shape");
    std::copy(k.begin(), k.end(), dst.keys);
    std::copy(v.begin(), v.end(), dst.values);
  });
}
} // namespace online
