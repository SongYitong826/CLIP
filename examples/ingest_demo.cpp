#include "index_vlsm.h"
#include <iostream>
#include <random>

int main() {
    const int d = 64;
    vlsm::VLSMIndex db(d, 1000); // 缓冲区 1000 条
    std::mt19937 rng(42);
    std::normal_distribution<float> dist;

    for (int i = 0; i < 5000; ++i) {
        std::vector<float> vec(d);
        for (auto& v : vec) v = dist(rng);
        db.insert(vec);
    }
    std::cout << "insert done, flush implicit\n";
    return 0;
}