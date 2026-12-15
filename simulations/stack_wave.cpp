// I-0006: registered work-conserving wave of independent dot products.
// Operands are predecoded. Simulation time does not include host I/O.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);
struct Op {
    char code;
    int lo, hi, split;
};
struct Node {
    int lo, hi;
    float value;
    int ready;
};
struct Context {
    std::vector<Node> stack;
    int pc = 0;
    float output = 0;
};
struct Geometry {
    int length, balanced, contexts, words, issue, mul, add;
};
int integer(const char* arg) {
    std::size_t end;
    const auto value = std::stoi(arg, &end);
    if (arg[end] || value < 0) throw std::invalid_argument("invalid integer");
    return value;
}
Geometry geometry(char** args) {
    Geometry g{integer(args[1]), integer(args[2]), integer(args[3]), integer(args[4]),
               integer(args[5]), integer(args[6]), integer(args[7])};
    if (g.length < 1 || g.length > 16384 || (g.length > 256 && g.length % 256) ||
        g.balanced > 1 || g.contexts < 1 || g.contexts > 16 || g.words < 1 ||
        g.words > 65536 || g.issue < 1 || g.issue > 2 || g.mul < 1 || g.mul > 32 ||
        g.add < 1 || g.add > 32)
        throw std::invalid_argument("invalid geometry");
    return g;
}

// Largest strict power-of-two prefix is the left child when pairs
// are reduced by levels with a carried odd tail.
void expression(std::vector<Op>& ops, int lo, int count, int stride, bool balanced) {
    if (count == 1) {
        if (stride == 1) ops.push_back({'M', lo, lo + 1, 0});
        else expression(ops, lo, stride, 1, balanced);
        return;
    }
    const int left = balanced ? int(std::bit_floor(unsigned(count - 1))) : count - 1;
    const int split = lo + left * stride;
    expression(ops, lo, left, stride, balanced);
    expression(ops, split, count - left, stride, balanced);
    ops.push_back({'A', lo, lo + count * stride, split});
}
std::vector<Op> program(Geometry g) {
    std::vector<Op> ops;
    if (g.length <= 256) expression(ops, 0, g.length, 1, g.balanced);
    else expression(ops, 0, g.length / 256, 256, g.balanced);
    ops.push_back({'S', 0, g.length, 0});
    return ops;
}
void emit(std::ofstream& file, int clock, int context, Op op) {
    const auto tick = u32(clock);
    file.write(reinterpret_cast<const char*>(&tick), 4);
    file.put(char(context)).put(op.code);
    for (auto v : {op.lo, op.hi, op.split}) {
        file.put(char(v & 255)).put(char(v >> 8));
    }
}
void simulate(Geometry g, const char* input, const char* trace, const std::string& layout) {
    if (layout != "single" && layout != "dual" && layout != "parity")
        throw std::invalid_argument("write organization");
    if (layout == "parity" && g.words % 2) throw std::invalid_argument("bank capacity");
    const auto ops = program(g);
    int peak = 0, sp = 0;
    for (auto op : ops) {
        sp += op.code == 'M' ? 1 : -1;
        peak = std::max(sp, peak);
    }
    if (sp || int(ops.size()) != 2 * g.length) throw std::logic_error("bad program");
    const int partitions = layout == "parity" ? 2 * ((g.contexts + 1) / 2) : g.contexts;
    if (peak * partitions > g.words) {
        std::cout << "{\"legal\":false,\"peak_words\":" << peak << "}\n";
        return;
    }
    // One activation and per-row weights. A product always reads both.
    std::vector<float> data((g.contexts + 1) * g.length);
    std::ifstream source(input, std::ios::binary);
    if (!source.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float))
        || source.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("operand shape");
    for (auto v : data) if (!std::isfinite(v)) throw std::runtime_error("nonfinite operand");
    std::ofstream out(trace, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<Context> rows(g.contexts);
    // Latencies are smaller than this rotating future write calendar.
    std::array<std::array<int, 64>, 2> ports;
    for (auto& slots : ports) slots.fill(-1);
    int clock = 0, start = 0, stores = 0, idle = 0, dual = 0;
    u64 live = 0, read_count = 0, write_count = 0;
    std::array<u64, 7> denial{};
    while (stores < g.contexts) {
        int issued = 0, next = start, reads = 0;
        bool mul = false, add = false, store = false;
        for (int j = 0; j < g.contexts; ++j) {
            const int id = (start + j) % g.contexts;
            auto& ctx = rows[id];
            if (ctx.pc == int(ops.size())) continue;
            const auto op = ops[ctx.pc];
            auto& stack = ctx.stack;
            const auto size = stack.size();
            const int need = op.code == 'M' ? 0 : (op.code == 'A' ? 2 : 1);
            const int completion = clock + (op.code == 'M' ? g.mul : g.add);
            if (size < unsigned(need)) throw std::logic_error("underflow");
            // Mutually exclusive first refusal per pending context and cycle.
            if (issued >= g.issue) { ++denial[0]; continue; }
            if ((need && stack.back().ready > clock) ||
                (need == 2 && stack[size-2].ready > clock)) { ++denial[1]; continue; }
            if (op.code == 'M' && mul) { ++denial[2]; continue; }
            if (op.code == 'A' && add) { ++denial[3]; continue; }
            if (op.code == 'S' && store) { ++denial[4]; continue; }
            if (reads + need > 2) { ++denial[5]; continue; }
            // The dual bound assigns one port per fixed-latency execution unit.
            const int port = layout == "parity" ? id % 2 : int(layout == "dual" && op.code == 'A');
            auto& writes = ports[port];
            if (op.code != 'S' && writes[completion % 64] == completion) {
                ++denial[6]; continue;
            }
            if (op.code != 'S') {
                writes[completion % 64] = completion;
                ++write_count;
            }
            reads += need;
            read_count += need;
            if (op.code == 'M') {
                mul = true;
                const float v = data[op.lo] * data[(id + 1) * g.length + op.lo];
                stack.push_back({op.lo, op.hi, v, completion});
            } else if (op.code == 'A') {
                add = true;
                const auto right = stack.back();
                stack.pop_back();
                auto& left = stack.back();
                if (left.lo != op.lo || left.hi != op.split || right.lo != op.split ||
                    right.hi != op.hi) throw std::logic_error("coverage");
                left = {op.lo, op.hi, left.value + right.value, completion};
            } else {
                if (size != 1 || stack.back().lo || stack.back().hi != g.length)
                    throw std::logic_error("result");
                store = true;
                ctx.output = stack.back().value;
                stack.pop_back();
                ++stores;
            }
            if (!stack.empty() && !std::isfinite(stack.back().value))
                throw std::runtime_error("nonfinite result");
            if (int(stack.size()) > peak) throw std::logic_error("stack");
            emit(out, clock, id, op);
            next = (id + 1) % g.contexts;
            ++ctx.pc;
            ++issued;
        }
        for (const auto& ctx : rows) live += ctx.stack.size();
        idle += !issued;
        dual += issued == 2;
        start = next;
        ++clock;
        if (clock > 2 * g.length * g.contexts * 33) throw std::logic_error("deadlock");
    }
    out.close();
    std::cout << "{\"legal\":true,\"cycles\":" << clock << ",\"peak_words\":" << peak
              << ",\"idle\":" << idle << ",\"dual\":" << dual << ",\"word_cycles\":" << live
              << ",\"reads\":" << read_count << ",\"writes\":" << write_count
              << ",\"refusals\":[";
    for (int i=0;i<7;++i) std::cout << (i ? "," : "") << denial[i];
    std::cout << "],\"bits\":[";
    for (int i=0;i<g.contexts;++i)
        std::cout << (i ? "," : "") << std::bit_cast<u32>(rows[i].output);
    std::cout << "]}\n";
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 10 && argc != 11) throw std::invalid_argument("expected L balanced C words issue mul add input trace");
        simulate(geometry(argv),argv[8],argv[9],argc == 11 ? argv[10] : "single");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
