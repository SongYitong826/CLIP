//  utils/io.h
#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <iomanip>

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

/* 
 * 从 fvecs 文件读取向量到一维 vector<float>，最多读取 max_vectors 条。
 * 参数：
 *   path        - fvecs 文件路径
 *   data        - 返回的一维向量存储区
 *   nout        - 实际读取的向量条数
 *   dout        - 向量维度
 *   max_vectors - 最大读取数量
 * 返回：
 *   true  - 成功读取至少 1 条
 *   false - 文件错误 或格式不合法
 */
inline bool read_fvecs_flat_limit(const std::string& path,
                                  std::vector<float>& data,
                                  size_t& nout,
                                  int& dout,
                                  size_t max_vectors)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;

    data.clear();
    nout = 0;
    dout = -1;

    int32_t d;

    while (nout < max_vectors && std::fread(&d, sizeof(d), 1, f) == 1) {
        // 初始化维度
        if (dout == -1) {
            dout = d;
        } 
        // 维度不一致 → fvecs 文件非法
        else if (d != dout) {
            std::fclose(f);
            return false;
        }

        // 确保 data 足够空间
        size_t old_size = data.size();
        data.resize(old_size + d);

        // 读向量内容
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

inline std::string format_with_m(float nn) {
    std::ostringstream oss;

    // 先用较高精度输出，比如保留 6 位小数
    oss << std::fixed << std::setprecision(6) << nn;

    std::string s = oss.str();

    // 去除末尾多余的 0
    s.erase(s.find_last_not_of('0') + 1);

    // 如果最后变成了 x.（例如 2.），去掉最后一个小数点
    if (!s.empty() && s.back() == '.') {
        s.pop_back();
    }

    // 拼接单位
    return s + "m";
}

} // namespace utils
} // namespace vlsm