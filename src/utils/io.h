//  utils/io.h
#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>

namespace vlsm {
namespace utils {

/* fvecs 文件读进一维 vector，返回 true 表示成功；nout 保存向量条数，dout 保存维度 */
inline bool read_fvecs_flat(const std::string& path,
    std::vector<float>& data,
    size_t& nout,
    int& dout) {
    
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;

        data.clear();
        nout = 0;
        dout = -1;

        int32_t d;
        while (std::fread(&d, sizeof(d), 1, f) == 1) {   // 先读维度
            if (dout == -1) dout = d;
            if (d != dout) { 
                std::fclose(f); 
                return false; // 维度必须一致
            } 

            size_t old_size = data.size();
            data.resize(old_size + d);
            if (std::fread(data.data() + old_size, sizeof(float), d, f) != size_t(d)) {
                std::fclose(f); 
                return false;
            }
            ++nout;
        }
        std::fclose(f);
        return nout > 0;
}

/* 读 ivecs 为一维连续数组: g0[0..k-1]g1[0..k-1]…   nout=查询数 kout=gt 宽度 */
inline bool read_ivecs_flat(const std::string& path,
    std::vector<int32_t>& data,
    size_t& nout,
    int& kout) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        data.clear(); nout = 0; kout = -1;
        int32_t k;
        while (std::fread(&k, sizeof(k), 1, f) == 1) {
            if (kout == -1) kout = k;
            if (k != kout) { std::fclose(f); return false; }
            size_t old = data.size();
            data.resize(old + k);
            if (std::fread(data.data() + old, sizeof(int32_t), k, f) != size_t(k)){ 
                std::fclose(f); 
                return false; 
            }
            ++nout;
    }
    std::fclose(f);
    return nout > 0;
}

} // namespace utils
} // namespace vlsm