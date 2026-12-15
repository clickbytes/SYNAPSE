#define P1_KERNEL_TEST
#include "packed.cpp"
#include <cstring>
#include <random>

using namespace memory_side;
int main(int argc, char **argv) {
  check(argc == 2);
  ifstream probes(argv[1], ios::binary);
  check(bool(probes));
  for (bool real : {true, false}) {
    mt19937 gen(17);
    auto fill = [&](V &v) {
      if (real)
        check(bool(probes.read((char *)v.data(), 4 * v.size())));
      else
        for (auto &x : v)
          x = (int(gen() >> 16) - 32768) / 16384.f;
    };
    V q(4096);
    Cache reference;
    if (!real)
      fill(q);
    vector<int> lengths =
        real ? vector<int>{1, 2, 3, 4}
             : vector<int>{1,   2,   3,   4,    5,    8,    9,     16,   64,
                           128, 256, 512, 1152, 4096, 8192, 32768, 40960};
    for (auto n : lengths) {
      V target(4096);
      if (real)
        fill(q);
      while (reference.keys.size() < size_t(n)) {
        reference.keys.emplace_back(1024);
        reference.values.emplace_back(1024);
        fill(reference.keys.back());
        fill(reference.values.back());
      }
      if (real)
        fill(target);
      else
        target = online::attend(q, reference, n - 1);
      for (auto route : {Route::central, Route::pinned, Route::nearby}) {
        History store(route);
        for (int i = 0; i < n - 1; i++)
          store.append(reference.keys[i], reference.values[i], i);
        auto init = store.traffic;
        store.traffic = {};
        store.append(reference.keys[n - 1], reference.values[n - 1], n - 1);
        auto y = store.attend(q, n - 1);
        check(y.size() == target.size() &&
              !memcmp(y.data(), target.data(), 4 * y.size()));
        auto t = store.traffic;
        cout << real << " " << n << " " << int(route) << " "
             << init.local_write + t.local_write << " "
             << init.backing_write + t.backing_write << " " << t.local_write
             << " " << t.local_read << " " << t.backing_write << " "
             << t.backing_read << " " << t.to_memory << " " << t.to_processor
             << "\n";
      }
    }
  }
  check(probes.peek() == EOF);
}
