// Input and output use little-endian FP32. Every attention call sees the
// complete prefix. Instrumentation resets immediately before that step's append.
#include "memory_side.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using memory_side::History;
using memory_side::Route;
using memory_side::Vector;

static void require(bool valid) {
    if (!valid)
        throw std::runtime_error("invalid trace or payload");
}

static void read_vector(std::istream &input, Vector &row) {
    require(bool(input.read(reinterpret_cast<char *>(row.data()),
                            static_cast<std::streamsize>(4 * row.size()))));
    if (!std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("nonfinite FP32 word");
}

int main(int argc, char **argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    require(argc == 3);
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(argv[2], std::ios::binary);
    require(bool(input) && bool(output));
    constexpr std::array<int, 8> checks{1, 4, 997, 998, 1152, 4097, 4098, 4099};
    std::array<History, 2> engines{History(Route::central), History(Route::nearby)};
    Vector k(1024), v(1024), q(4096);
    for (int n = 1; n <= checks.back(); ++n) {
        read_vector(input, k);
        read_vector(input, v);
        bool probe = std::binary_search(checks.begin(), checks.end(), n);
        if (probe)
            read_vector(input, q);
        for (auto &store : engines) {
            store.traffic = {};
            store.append(k, v, n - 1);
            require(store.size() == static_cast<size_t>(n));
            if (!probe) continue;
            auto y = store.attend(q, n - 1);
            require(y.size() == 4096);
            const auto &t = store.traffic;
            std::cout << n << ' ' << t.backing_write << ' ' << t.backing_read << ' '
                      << t.to_memory << ' ' << t.to_processor << '\n';
            output.write(reinterpret_cast<const char *>(y.data()), 4 * y.size());
        }
    }
    require(input.peek() == EOF);
    output.close();
    require(bool(output));
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
