#define P1_KERNEL_TEST
#include "packed.cpp"
#include <iomanip>
#include <random>

// Deterministic signed dyadic inputs avoid implementation-specific
// distributions.
int main(int argc, char **argv) {
  if (argc == 3) {
    ifstream in(argv[1], ios::binary);
    ofstream out(argv[2], ios::binary);
    float x;
    while (in.read((char *)&x, 4)) {
      try {
        Binary16 y(x);
        out.write((char *)y.data, 2);
      } catch (const runtime_error &) {
        out.put(255);
        out.put(255);
      }
    }
    return !in.eof() || !out;
  }
  bool half = argc == 2 && string(argv[1]) == "half";
  HalfCache narrow;
  mt19937 gen(17);
  auto fill = [&](V &v) {
    for (auto &x : v)
      x = (int(gen() >> 16) - 32768) / 16384.f;
  };
  V q(4096);
  fill(q);
  Cache c;
  int n;
  while (cin >> n) {
    check(n >= 1 && n <= 40960);
    while (c.keys.size() < size_t(n)) {
      c.keys.emplace_back(1024);
      c.values.emplace_back(1024);
      fill(c.keys.back());
      fill(c.values.back());
      if (half)
        narrow.append(c.keys.back(), c.values.back(), c.keys.size() - 1);
    }
    V ref = attend(q, c, n - 1),
      y = half ? online::attend(q, narrow, n - 1) : online::attend(q, c, n - 1);
    check(ref.size() == 4096 && ref.size() == y.size());
    double peak = 0;
    int different = 0;
    for (size_t j = 0; j < y.size(); ++j) {
      double diff = abs(double(ref[j]) - y[j]);
      check(isfinite(ref[j]) && isfinite(y[j]) &&
            (half || diff <= 2e-5 + 2e-5 * abs(ref[j])));
      peak = max(peak, diff);
      different += ref[j] != y[j];
    }
    cout << n << " " << setprecision(17) << peak << " " << different << "\n";
  }
}
