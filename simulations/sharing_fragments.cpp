// Scheduled P1 replay. Only a token boundary releases the private registers.
#define P1_KERNEL_TEST
#include "packed.cpp"
#include <array>

namespace {
constexpr int lanes = 4, steps = 3, instructions = 697, vocabulary = 151936;
constexpr array<size_t, 9> widths = {
    4096, 1024, 1024, 4096, 2560, 9728, 9728, 2560, vocabulary};
using Program = array<array<unsigned char, 6>, instructions>;

struct Fragment {
  int first, stop;
  vector<int> ids;
};

struct Context {
  int pos = 0, token = -1, predicted = -1;
  map<int, V> registers;
  map<int, Cache> histories;
};

bool boundary(int pc) {
  return pc == 0 || pc == instructions ||
         (28 <= pc && pc <= 693 && (pc - 28) % 19 == 0);
}

// Validate the full schedule before reading weights. A lane can resume only
// where it stopped. Different lanes at the same PC may have different ages.
vector<Fragment> schedule() {
  int count;
  check(bool(cin >> count) && count > 0 && count <= lanes * steps * 37);
  vector<Fragment> plan(count);
  array<int, lanes> cursor{};
  for (auto &s : plan) {
    int n;
    check(bool(cin >> s.first >> s.stop >> n) && boundary(s.first) &&
          boundary(s.stop) && s.first < s.stop && n >= 1 && n <= lanes);
    s.ids.resize(n);
    array<bool, lanes> used{};
    for (int &id : s.ids) {
      check(bool(cin >> id) && id >= 0 && id < lanes && !used[id]);
      used[id] = true;
      check(cursor[id] < steps * instructions &&
            cursor[id] % instructions == s.first);
      cursor[id] += s.stop - s.first;
    }
  }
  for (int end : cursor)
    check(end == steps * instructions);
  cin >> ws;
  check(cin.eof());
  return plan;
}

Program read_program(const char *path) {
  ifstream f(path, ios::binary);
  check(f.get() == 'P' && f.get() == 1);
  Program program;
  for (int pc = 0; pc < instructions; ++pc) {
    auto &ins = program[pc];
    check(bool(f.read(reinterpret_cast<char *>(ins.data()), 6)));
    check(ins[0] <= 10 && (ins[0] == 0) == (pc == instructions - 1) &&
          (ins[0] == 1) == (pc == 0));
    if (boundary(pc) && pc)
      check(ins[0] == 3 && ins[1] == 1 && ins[2] == 0);
  }
  check(f.peek() == EOF);
  return program;
}
} // namespace

int main(int argc, char **argv) try {
  check(argc == 5);
  ifstream model(argv[1], ios::binary | ios::ate);
  const auto bytes = model.tellg();
  check(bytes > 0);
  const auto program = read_program(argv[2]);
  int count;
  check(bool(cin >> count) && count > 0 && count <= 512);
  vector<Tensor> tensors(count);
  for (auto &t : tensors) {
    check(bool(cin >> t.offset >> t.rows >> t.width >> t.bytes) &&
          t.offset >= 0 && t.rows > 0 && t.rows <= 200000 &&
          t.width > 0 && t.width <= 65536 &&
          (t.bytes == 4 || ((t.bytes == 144 || t.bytes == 210) && t.width % 256 == 0)));
    long long size = 1LL * t.bytes * t.rows * t.width / (t.bytes == 4 ? 1 : 256);
    check(t.offset <= static_cast<long long>(bytes) - size);
  }
  array<Context, lanes> contexts;
  for (auto &c : contexts)
    check(bool(cin >> c.token) && c.token >= 0 && c.token < vocabulary);
  const auto plan = schedule();
  array<V, steps * lanes> probes;
  array<size_t, steps * lanes> saved{};
  ofstream log(argv[4]);
  check(bool(log));
  for (const auto &s : plan) {
    for (int pc = s.first; pc < s.stop; ++pc) {
      const auto [op, d, a, b, low, high] = program[pc];
      const int id = low + 256 * high;
      vector<V> remaining;
      for (size_t j = 0; j < s.ids.size(); ++j) {
        const int lane = s.ids[j];
        auto &c = contexts[lane];
        const int index = lanes * c.pos + lane;
        auto &r = c.registers;
        weight_bytes = 0;
        auto record = [&](size_t size, size_t kv = 0) {
          log << index << ' ' << c.token << ' ' << pc << ' ' << int(op) << ' '
              << int(d) << ' ' << int(a) << ' ' << int(b) << ' ' << id << ' '
              << weight_bytes << ' ' << size << ' ' << kv << '\n';
        };
        if (op == 0) {
          check(saved[index] == widths.size() && c.predicted >= 0 &&
                c.histories.size() == 36);
          record(0);
          ++c.pos;
          c.token = c.predicted;
          c.predicted = -1;
          r.clear();
          continue;
        }
        V y;
        if (op == 1) {
          y = project(model, tensors.at(id), {}, c.token);
        } else {
          const V &x = r.at(a);
          switch (op) {
          case 2:
            if (j == 0) {
              vector<const V *> others;
              for (size_t k = 1; k < s.ids.size(); ++k)
                others.push_back(&contexts[s.ids[k]].registers.at(a));
              y = project(model, tensors.at(id), x, -1, others, &remaining);
            } else {
              y = move(remaining.at(j - 1));
            }
            break;
          case 3:
            y = norm(model, tensors.at(id), x);
            break;
          case 4:
            y = rotate_heads(x, c.pos);
            break;
          case 5: {
            auto &cache = c.histories[id];
            check(x.size() == 1024 && r.at(b).size() == 1024 &&
                  cache.keys.size() == size_t(c.pos));
            cache.keys.push_back(x);
            cache.values.push_back(r.at(b));
            record(0, 4 * (x.size() + r.at(b).size()));
            continue;
          }
          case 6:
            y = attend(x, c.histories.at(id), c.pos);
            break;
          case 7:
          case 8: {
            const auto &z = r.at(b);
            check(x.size() == z.size());
            y = x;
            for (size_t k = 0; k < x.size(); ++k)
              y[k] = op == 7 ? x[k] + z[k] : x[k] * z[k];
            break;
          }
          case 9:
            y = x;
            for (auto &v : y)
              v = v / (1 + exp(-double(v)));
            break;
          case 10: {
            check(x.size() == widths.at(saved[index]++));
            if (x.size() == vocabulary)
              c.predicted = max_element(x.begin(), x.end()) - x.begin();
            auto &out = probes[index];
            out.insert(out.end(), x.begin(), x.end());
            record(0);
            continue;
          }
          default:
            check(false);
          }
        }
        for (float v : y)
          check(isfinite(v));
        record(y.size(), op == 6 ? size_t(c.pos + 1) * 2048 * 4 : 0);
        r[d] = move(y);
      }
    }
  }
  log.close();
  check(bool(log));
  ofstream trace(argv[3], ios::binary);
  for (const auto &row : probes)
    check(bool(trace.write(reinterpret_cast<const char *>(row.data()),
                           sizeof(float) * row.size())));
  trace.close();
  check(bool(trace));
} catch (const exception &e) {
  cerr << e.what() << '\n';
  return 1;
}
