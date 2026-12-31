// c++ -O3 -std=c++17 -fno-vectorize -fno-slp-vectorize cache-memory.cpp -o scan
// ./scan     (CSV on stdout; scalar flags and compiler barrier target Clang.)
// One thread, one input array. Report elapsed time, not hardware cache events.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using Pixel = std::uint32_t;
using Sum = std::uint64_t;
using Clock = std::chrono::steady_clock;

[[gnu::noinline]] Sum rows(const Pixel* a, std::size_t n, std::size_t stride) {
    Sum total = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            total += a[i * stride + j];
    return total;
}

[[gnu::noinline]] Sum columns(const Pixel* a, std::size_t n, std::size_t stride) {
    Sum total = 0;
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i)
            total += a[i * stride + j];
    return total;
}

struct Sample {
    std::size_t n, stride;
    int pair, order;
    bool by_row;
    long long elapsed_ns;
    Sum checksum;
};

int main() {
    constexpr std::size_t max_n = 2048, alignment = 128;
    constexpr std::size_t count = max_n * (max_n + 16);
    std::vector<Pixel> storage(count + alignment / sizeof(Pixel));
    void* ptr = storage.data();
    std::size_t bytes = storage.size() * sizeof(Pixel);
    auto* a = static_cast<Pixel*>(std::align(alignment, count * sizeof(Pixel), ptr, bytes));
    if (!a) throw std::runtime_error("alignment failed");

    std::vector<Sample> results;
    results.reserve(80);
    for (const std::size_t n : {256, 1024, 2048}) {
        for (const std::size_t padding : {0, 16}) {
            if (padding && n != max_n) continue;
            const auto stride = n + padding;
            Sum expected = 0;
            // Same pixel values with and without padding. Skip the extra elements.
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    Pixel value = (i * 73 + j * 19 + 1) % 251;
                    a[i * stride + j] = value;
                    expected += value;
                }
            // Discard two warm-up pairs, then alternate which scan runs first.
            for (int pair = -2; pair < 10; ++pair) {
                for (int order = 0; order < 2; ++order) {
                    const bool by_row = ((pair + order) % 2 == 0);
                    const auto kernel = by_row ? rows : columns;
                    const auto start = Clock::now();
                    // Compiler barriers prevent reuse of the sum across trials.
                    // They do NOT empty caches or serialize the processor.
                    asm volatile("" ::: "memory");
                    const Sum result = kernel(a, n, stride);
                    asm volatile("" : : "r"(result) : "memory");
                    const auto finish = Clock::now();
                    if (result != expected) throw std::runtime_error("bad sum");
                    if (pair >= 0) {
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            finish - start).count();
                        results.push_back({n, stride, pair, order, by_row, ns, result});
                    }
                }
            }
        }
    }
    std::cout << "n,stride_elements,pair,order,scan,elapsed_ns,checksum\n";
    for (const auto& s : results)
        std::cout << s.n << ',' << s.stride << ',' << s.pair << ',' << s.order
                  << ',' << (s.by_row ? "row" : "column") << ',' << s.elapsed_ns
                  << ',' << s.checksum << '\n';
}
