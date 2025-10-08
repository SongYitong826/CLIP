#pragma once
#include "buffer.h"
#include "level.h"
#include <vector>

namespace vlsm {

class VLSMIndex {
public:
    explicit VLSMIndex(int d, int buffer_capacity = 10000);
    void insert(const std::vector<float>& vec);
    void flush();   // 把 buffer → level 0
    void build_ivf();   // 把缓冲区建成 IVF 块
    std::vector<int64_t> ann_search(const float* q, int k) const;
private:
    int d_;
    Buffer buffer_;
    std::vector<std::unique_ptr<Level>> levels_;
};

}  // namespace vlsm