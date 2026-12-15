#include "blocks.hpp"
#include "memory_side.hpp"
#include "online.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <vector>
using namespace std;
using V = vector<float>;
void check(bool ok) {
  if (!ok)
    throw runtime_error("invalid program, tensor or value");
}
static long long weight_bytes = 0;
struct Tensor {
  long long offset;
  int rows, width, bytes;
};
struct Binary16 {
  unsigned char data[2];
  Binary16(float value) {
    auto bits = bit_cast<uint32_t>(value);
    unsigned e = (bits >> 23) & 255;
    check(e <= 142);
    unsigned h = 0;
    if (e >= 102) {
      unsigned shift = e >= 113 ? 13 : 126 - e;
      unsigned m = (bits & 0x7fffff) | 0x800000;
      unsigned rounded =
          (m + ((1u << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift;
      h = rounded + (e >= 113 ? (e - 113) << 10 : 0);
      check(h < 0x7c00);
    }
    h |= (bits >> 16) & 0x8000;
    data[0] = h & 255;
    data[1] = h >> 8;
  }
  operator float() const { return packed::half_value(data); }
};
struct HalfCache {
  static_assert(sizeof(Binary16) == 2);
  vector<vector<Binary16>> keys, values;
  void append(const V &k, const V &v, int pos) {
    check(keys.size() == size_t(pos));
    keys.emplace_back(k.begin(), k.end());
    values.emplace_back(v.begin(), v.end());
    for (auto *row : {&keys.back(), &values.back()})
      for (auto x : *row)
        check(isfinite(float(x)));
  }
};
struct Cache {
  vector<V> keys, values;
};
double dot(const float *a, const float *b, int n) {
  double sum = 0;
  for (int i = 0; i < n; i++)
    sum += double(a[i]) * b[i];
  return sum;
}
// Only MATVEC uses the experimental reduction. Keep norms and attention intact.
double projection_dot(const float *a, const float *b, int n) {
#ifdef P1_TREE
  check(n % 128 == 0);
  float total = 0;
  for (int i = 0; i < n; i += 128) {
    float beat[128];
    for (int j = 0; j < 128; ++j)
      beat[j] = a[i+j] * b[i+j];
    for (int k = 64; k; k /= 2)
      for (int j = 0; j < k; ++j)
        beat[j] = beat[2*j] + beat[2*j+1];
    total += beat[0];
  }
  return total;
#else
  return dot(a, b, n);
#endif
}

#ifdef P1_TREE
static vector<long long> token_bytes;
static int rotation;
static bool audit_rows;
static long long projections, row_count, activation_bytes, mismatches;

V rotate_rows(ifstream &f, Tensor t, const V &x, int stride) {
  check(t.rows % rotation == 0);
  V out(t.rows);
  vector<unsigned char> data(rotation * stride);
  V decoded(rotation * 256), reference(audit_rows ? t.width : 0);
  ++projections;
  for (int base = 0; base < t.rows; base += rotation) {
    check(bool(f.read((char *)data.data(), data.size())));
    weight_bytes += data.size();
    for (int col = 0; col < t.width; col += 256) {
      for (int r = 0; r < rotation; ++r) {
        float *block = decoded.data() + 256 * r;
        (t.bytes == 144 ? packed::q4 : packed::q6)(
            data.data() + r * stride + col / 256 * t.bytes, block);

      }
      for (int half : {0, 128}) {
        float activation[128];
        copy_n(x.data() + col + half, 128, activation);
        activation_bytes += sizeof(activation);
        for (int r = 0; r < rotation; ++r)
          out[base + r] += float(projection_dot(decoded.data() + 256 * r + half,
                                              activation, 128));
      }
    }
    row_count += rotation;
    if (audit_rows)
      for (int r = 0; r < rotation; ++r) {
        const auto *src = data.data() + r * stride;
        for (int j = 0; j < t.width; j += 256, src += t.bytes)
          (t.bytes == 144 ? packed::q4 : packed::q6)(src, reference.data() + j);
        float expected = projection_dot(reference.data(), x.data(), t.width);
        mismatches += bit_cast<uint32_t>(out[base + r]) != bit_cast<uint32_t>(expected);
      }
  }
  return out;
}
#endif

V project(ifstream &f, Tensor t, const V &x, int token,
          const vector<const V *> &other = {}, vector<V> *results = nullptr) {
  bool embed = token >= 0;
  check(t.width > 0 && t.width <= 65536 && t.width % 256 == 0 && t.rows > 0 &&
        t.rows <= 200000 && (t.bytes == 144 || t.bytes == 210));
  check(embed ? token < t.rows : x.size() == size_t(t.width));
  if (!other.empty()) {
    check(!embed && results);
    for (auto src : other)
      check(src->size() == x.size());
    results->assign(other.size(), V(t.rows));
  }
  int stride = t.width / 256 * t.bytes;
  f.seekg(t.offset + (embed ? token * 1LL * stride : 0));
#ifdef P1_TREE
  if (!embed && rotation) {
    check(other.empty());
    return rotate_rows(f, t, x, stride);
  }
#endif
  V out(embed ? t.width : t.rows), w(t.width);
  vector<unsigned char> data(stride);
  for (int i = 0; i < (embed ? 1 : t.rows); i++) {
    check(bool(f.read((char *)data.data(), stride)));
    weight_bytes += stride;
    for (int j = 0; j < t.width; j += 256)
      (t.bytes == 144 ? packed::q4 : packed::q6)(
          data.data() + j / 256 * t.bytes, w.data() + j);
    if (embed)
      return w;
    out[i] = projection_dot(w.data(), x.data(), t.width);
    for (size_t j = 0; j < other.size(); j++)
      (*results)[j][i] = projection_dot(w.data(), other[j]->data(), t.width);
  }
  return out;
}
V norm(ifstream &f, Tensor t, V x) {
  check(t.bytes == 4 && t.width > 0 && t.width <= 65536 &&
        x.size() % t.width == 0);
  V gain(t.width);
  f.seekg(t.offset);
  check(bool(f.read((char *)gain.data(), 4 * t.width)));
  weight_bytes += 4 * t.width;
  for (size_t p = 0; p < x.size(); p += t.width) {
    auto v = x.data() + p;
    double div = sqrt(dot(v, v, t.width) / t.width + 1e-6);
    for (int j = 0; j < t.width; j++)
      v[j] = v[j] / div * gain[j];
  }
  return x;
}
V rotate_heads(V x, int pos) {
  check(x.size() % 128 == 0);
  for (size_t p = 0; p < x.size(); p += 128)
    for (int j = 0; j < 64; j++) {
      double a = pos * pow(1e6, -j / 64.);
      float u = x[p + j], v = x[p + j + 64];
      x[p + j] = u * cos(a) - v * sin(a);
      x[p + j + 64] = u * sin(a) + v * cos(a);
    }
  return x;
}
V attend(const V &q, const Cache &c, int pos) {
  check(q.size() == 4096 && c.keys.size() >= size_t(pos + 1) &&
        c.values.size() == c.keys.size());
  V out(4096);
  for (int h = 0; h < 32; h++) {
    int base = (h / 4) * 128;
    vector<double> scores;
    for (int k = 0; k <= pos; k++)
      scores.push_back(dot(q.data() + 128 * h, c.keys[k].data() + base, 128) /
                       sqrt(128.));
    double m = *max_element(scores.begin(), scores.end()), den = 0;
    for (auto &s : scores)
      den += s = exp(s - m);
    for (int j = 0; j < 128; j++) {
      double sum = 0;
      for (int i = 0; i <= pos; i++)
        sum += scores[i] * c.values[i][base + j];
      out[128 * h + j] = sum / den;
    }
  }
  return out;
}
#ifndef P1_KERNEL_TEST
// P1 descriptor stream. Registers reset per token, cache persists per layer.
int main(int argc, char **argv) try {
#ifdef P1_TREE
  if (argc >= 6 && string(argv[argc-2]) == "--rotate") {
    string arg = argv[argc-1];
    audit_rows = arg == "check4" || arg == "check8";
    check(audit_rows || arg == "4" || arg == "8");
    rotation = arg.back() - '0';
    argc -= 2;
  }
#endif
  check(argc >= 4 && argc <= 9);
  bool streaming = argc == 9;
  bool half = streaming && string(argv[8]) == "fp16";
  string mode = streaming ? argv[8] : "";
  bool placed = mode == "nearby" || mode == "central" || mode == "pinned";
  using memory_side::Route;
  Route route = mode == "nearby"   ? Route::nearby
                : mode == "pinned" ? Route::pinned
                                   : Route::central;
  if (streaming)
    check(placed || half || mode == "online");
  ofstream traffic;
  if (placed)
    traffic.open(string(argv[4]) + ".traffic");
  ofstream log;
  if (argc >= 5)
    log.open(argv[4]);
  ifstream f(argv[1], ios::binary), program(argv[2], ios::binary);
  ofstream trace(argv[3], ios::binary);
  map<int, Tensor> tensors;

  int count;
  check(bool(cin >> count) && count > 0 && count <= 512);
  for (int i = 0; i < count; i++) {
    auto &t = tensors[i];
    check(bool(cin >> t.offset >> t.rows >> t.width >> t.bytes) &&
          t.offset >= 0);
  }

  int group = argc >= 6 ? stoi(argv[5]) : 1;
  check(group >= 1 && group <= 128);
  int contexts = argc >= 7 ? stoi(argv[6]) : 1;
  check(contexts == 1 || contexts == group);
  int split = argc >= 8 ? stoi(argv[7]) : 0;
  check(split >= 0 && (!split || contexts == 2));
  vector<int> predictions(contexts, -1);
  vector<map<int, Cache>> histories(contexts);
  vector<map<int, HalfCache>> narrow(contexts);
  vector<map<int, memory_side::History>> placed_kv(contexts);
  vector<int> tokens;
  int input;
  while (cin >> input) {
    check(tokens.size() < 40960 && input >= -1);
    tokens.push_back(input);
  }
  check(!tokens.empty() && cin.eof() && tokens.size() % contexts == 0);
  for (size_t base = 0; base < tokens.size();) {
    size_t batch = 1;
    if (contexts > 1)
      batch = contexts;
    else if (tokens[base] >= 0) {
      while (batch < size_t(group) && base + batch < tokens.size() &&
             tokens[base + batch] >= 0)
        batch++;
    }
    for (int j = 0; j < contexts; j++) {
      if (tokens[base + j] == -1) {
        check(predictions[j] >= 0);
        tokens[base + j] = predictions[j];
      }
      predictions[j] = -1;
    }
    vector<map<int, V>> registers(batch);
    vector<V> probes(batch);
    program.clear();
    program.seekg(0);
    check(program.get() == 'P' && program.get() == 1);

    auto segment = [&](size_t first, size_t stop, int pc, int end) {
      program.clear();
      program.seekg(2 + 6LL * pc);

      while (true) {
        if (pc == end)
          return;
        unsigned char ins[6];
        check(bool(program.read((char *)ins, 6)));
        auto [op, d, a, b, l, h] = ins;
        int id = l + 256 * h;
        vector<V> remaining;
        for (size_t lane = first; lane < stop; lane++) {
          int index = int(base + lane), pos = index / contexts,
              token = tokens[index];
          auto &caches = histories[index % contexts];
          auto &banks = placed_kv[index % contexts];
          auto report = [&](auto &store) {
            auto &t = store.traffic;
            check(bool(traffic << index << " " << pc << " " << id << " "
                               << t.local_write << " " << t.local_read << " "
                               << t.backing_write << " " << t.backing_read
                               << " " << t.to_memory << " " << t.to_processor
                               << "\n"));
            t = {};
          };
          int &predicted = predictions[index % contexts];
          auto &r = registers[lane];
          weight_bytes = 0;
          auto record = [&](size_t size, size_t kv = 0) {
            if (argc >= 5)
              check(bool(log << index << " " << token << " " << pc << " "
                             << int(op) << " " << int(d) << " " << int(a) << " "
                             << int(b) << " " << id << " " << weight_bytes
                             << " " << size << " " << kv << "\n"));
          };
          if (!op) {
            record(0);
            continue;
          }
          V y;
          if (op == 1)
            y = project(f, tensors.at(id), {}, token);
          else {
            const V &x = r.at(a);
            switch (op) {
            case 2:
              if (lane == first) {
                vector<const V *> other;
                for (size_t j = first + 1; j < stop; j++)
                  other.push_back(&registers[j].at(a));
                y = project(f, tensors.at(id), x, -1, other, &remaining);
              } else
                y = move(remaining.at(lane - first - 1));
              break;
            case 3:
              y = norm(f, tensors.at(id), x);
              break;
            case 4:
              y = rotate_heads(x, pos);
              break;
            case 5: {
              if (placed) {
                auto &store = banks.try_emplace(id, route).first->second;
                store.append(x, r.at(b), pos);
                report(store);
                record(0, sizeof(online::Position));
                continue;
              }
              if (half) {
                check(x.size() == 1024 && r.at(b).size() == 1024);
                narrow[index % contexts][id].append(x, r.at(b), pos);
                record(0, 2 * (x.size() + r.at(b).size()));
                continue;
              }
              auto &c = caches[id];
              check(x.size() == 1024 && r.at(b).size() == 1024 &&
                    c.keys.size() == size_t(pos));
              c.keys.push_back(x);
              c.values.push_back(r.at(b));
              record(0, 4 * (x.size() + r.at(b).size()));
              continue;
            }
            case 6:
              if (placed) {
                auto &store = banks.at(id);
                y = store.attend(x, pos);
                report(store);
              } else if (half)
                y = online::attend(x, narrow[index % contexts].at(id), pos);
              else
                y = streaming ? online::attend(x, caches.at(id), pos)
                              : attend(x, caches.at(id), pos);
              break;
            case 7:
            case 8: {
              auto &z = r.at(b);
              check(x.size() == z.size());
              y = x;
              for (size_t j = 0; j < x.size(); j++)
                y[j] = op == 7 ? x[j] + z[j] : x[j] * z[j];
              break;
            }
            case 9:
              y = x;
              for (auto &v : y)
                v = v / (1 + exp(-double(v)));
              break;
            case 10:
              if (x.size() == 151936)
                predicted = max_element(x.begin(), x.end()) - x.begin();
              probes[lane].insert(probes[lane].end(), x.begin(), x.end());
              record(0);
              continue;
            default:
              check(false);
            }
          }
          for (float v : y)
            check(isfinite(v));
          record(y.size(),
                 op == 6 ? size_t(pos + 1) * 2048 * (half ? 2 : 4) : 0);
          r[d] = move(y);
        }
        if (!op) {
          check(end < 0 && program.peek() == EOF);
          break;
        }
        pc++;
      }
    };
    if (split && base > 0) {
      segment(0, 1, 0, split);
      segment(1, 2, 0, split);
      segment(0, 2, split, -1);
    } else
      segment(0, batch, 0, -1);
    for (auto &row : probes)
      check(bool(trace.write((const char *)row.data(), 4 * row.size())));
#ifdef P1_TREE
    if (rotation) {
      check(batch == 1);
      token_bytes.push_back(activation_bytes);
    }
#endif
    base += batch;
  }
  if (argc >= 5) {
    log.close();
    check(bool(log));
  }
  if (placed) {
    traffic.close();
    check(bool(traffic));
  }
#ifdef P1_TREE
  if (rotation) {
    ofstream stats(string(argv[3]) + ".rows");
    stats << projections << ' ' << row_count << ' ' << activation_bytes << ' '
          << mismatches << ' ' << audit_rows;
    long long previous = 0;
    for (auto cumulative : token_bytes) {
      stats << ' ' << cumulative - previous;
      previous = cumulative;
    }
    stats.close();
    check(bool(stats));
  }
#endif
  trace.close();
  check(bool(trace));
} catch (const exception &e) {
  cerr << e.what();
  return 1;
}
#endif
