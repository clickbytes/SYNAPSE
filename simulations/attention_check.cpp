#define P1_KERNEL_TEST
#include "packed.cpp"
#include <iomanip>
#include <random>

// Deterministic signed dyadic inputs avoid implementation-specific
// distributions.
int main() {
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
    }
    V ref = attend(q, c, n - 1), y = online::attend(q, c, n - 1);
    check(ref.size() == 4096 && ref.size() == y.size());
    double peak = 0;
    int different = 0;
    for (size_t j = 0; j < y.size(); ++j) {
      double diff = abs(double(ref[j]) - y[j]);
      check(isfinite(ref[j]) && isfinite(y[j]) &&
            diff <= 2e-5 + 2e-5 * abs(ref[j]));
      peak = max(peak, diff);
      different += ref[j] != y[j];
    }
    cout << n << " " << setprecision(17) << peak << " " << different << "\n";
  }
}
