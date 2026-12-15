// Stream the frozen Qwen3 fixture. The root merges states one peer at a time.
#include "online.hpp"
#include <fstream>
#include <iostream>

using Vector = std::vector<float>;
using Bank = std::array<online::Head, 32>;

static void check(bool valid) {
    if (!valid) throw std::runtime_error("invalid shard input");
}

static void merge(online::Head& a, const online::Head& b) {
    const double peak = std::max(a.peak, b.peak);
    const double left = std::exp(a.peak - peak), right = std::exp(b.peak - peak);
    a.den = left * a.den + right * b.den;
    for (int j=0; j<128; ++j) a.sum[j] = left*a.sum[j] + right*b.sum[j];
    a.peak = peak;
}

int main(int argc, char **argv) try {
    check(argc == 3);
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    check(bool(input) && bool(out));
    std::vector<online::Position> kv;
    int pos=0;
    for (int n : {1,4,997,998,1152,4097,4098,4099}) {
        while (pos<n) {
            auto& row=kv.emplace_back();
            check(bool(input.read(reinterpret_cast<char*>(&row),sizeof(row))));
            ++pos;
        }
        Vector q(4096);
        check(bool(input.read(reinterpret_cast<char*>(q.data()),16384)));
        if (n<997) continue;
        auto get=[&](int i,online::Position& x){ x=kv.at(i); };
        Vector original=online::reduce(q,n-1,get);
        out.write(reinterpret_cast<const char*>(original.data()),16384);
        std::array<Bank,4> partial{};
        int offset=0;
        for (int shard=0;shard<4;++shard) {
            int length=n/4+(shard<n%4);
            std::cout << offset << ' ' << length << ' ';
            for (int i=0;i<length;++i) {
                const auto& row=kv.at(offset+i);
                for (int h=0;h<32;++h) {
                    const int k=h/4*128;
                    partial[shard][h].add(q.data()+128*h,row.keys+k,row.values+k);
                }
            }
            offset+=length;
        }
        check(offset==n);
        for (int shard=1;shard<4;++shard)
            for (int h=0;h<32;++h) merge(partial[0][h],partial[shard][h]);
        Vector y;
        for (const auto& head:partial[0])
            for (double v:head.sum) y.push_back(static_cast<float>(v/head.den));
        out.write(reinterpret_cast<const char*>(y.data()),16384);
        std::cout << '\n';
    }
    check(input.peek()==EOF);
    out.close();
    check(bool(out));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
