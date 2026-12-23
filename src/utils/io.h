//  utils/io.h
#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <iomanip>

namespace vlsm {
namespace utils {

/* Read fvecs file into vector<float>, returns true if successful; nout stores the number of vectors, dout stores the dimension */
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
        while (std::fread(&d, sizeof(d), 1, f) == 1) {   // Read dimension first
            if (dout == -1) dout = d;
            if (d != dout) { 
                std::fclose(f); 
                return false; // Dimensions must be consistent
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

/* Read bvecs file into vector<uint8_t>, returns true if successful; nout stores the number of vectors, dout stores the dimension */
inline bool read_bvecs_flat(const std::string& path,
    std::vector<uint8_t>& data,
    size_t& nout,
    int& dout) {

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;

        data.clear();
        nout = 0;
        dout = -1;

        int32_t d;
        while (std::fread(&d, sizeof(d), 1, f) == 1) {   // Read dimension first
            if (dout == -1) dout = d;
            if (d != dout) {
                std::fclose(f);
                return false; // Dimensions must be consistent
            }

            size_t old_size = data.size();
            data.resize(old_size + d);
            if (std::fread(data.data() + old_size, sizeof(uint8_t), d, f) != size_t(d)) {
                std::fclose(f);
                return false;
            }
            ++nout;
        }
        std::fclose(f);
        return nout > 0;
}

/* Read bvecs file into vector<float>, converting each uint8_t entry to float */
inline bool read_bvecs_flat(const std::string& path,
    std::vector<float>& data,
    size_t& nout,
    int& dout) {

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;

        data.clear();
        nout = 0;
        dout = -1;

        int32_t d;
        std::vector<uint8_t> buffer;
        while (std::fread(&d, sizeof(d), 1, f) == 1) {
            if (dout == -1) dout = d;
            if (d != dout) {
                std::fclose(f);
                return false;
            }

            buffer.resize(d);
            if (std::fread(buffer.data(), sizeof(uint8_t), d, f) != size_t(d)) {
                std::fclose(f);
                return false;
            }

            size_t old_size = data.size();
            data.resize(old_size + d);
            for (int i = 0; i < d; ++i) {
                data[old_size + i] = static_cast<float>(buffer[i]);
            }
            ++nout;
        }
        std::fclose(f);
        return nout > 0;
}

/* 
 * Read vectors from fvecs file into vector<float>, up to max_vectors.
 * Parameters:
 *   path        - path to the fvecs file
 *   data        - 1D vector storage for the result
 *   nout        - actual number of vectors read
 *   dout        - vector dimension
 *   max_vectors - maximum number of vectors to read
 * Returns:
 *   true  - successfully read at least 1 vector data
 *   false - file error or invalid format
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
        // Initialize dimension
        if (dout == -1) {
            dout = d;
        } 
        // Inconsistent dimensions -> invalid fvecs file
        else if (d != dout) {
            std::fclose(f);
            return false;
        }

        // Ensure data has enough space
        size_t old_size = data.size();
        data.resize(old_size + d);

        // Read vector content
        if (std::fread(data.data() + old_size, sizeof(float), d, f) != size_t(d)) {
            std::fclose(f);
            return false;
        }

        ++nout;
    }

    std::fclose(f);
    return nout > 0;
}

/* Read ivecs into a continuous array: g0[0..k-1]g1[0..k-1]... nout=number of queries, kout=ground truth width */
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

    // Output with higher precision, e.g., 6 decimal places
    oss << std::fixed << std::setprecision(6) << nn;

    std::string s = oss.str();

    // Remove trailing zeros
    s.erase(s.find_last_not_of('0') + 1);

    // If it ends with a dot (e.g., 2.), remove the dot
    if (!s.empty() && s.back() == '.') {
        s.pop_back();
    }

    // Append unit
    return s + "m";
}

} // namespace utils
} // namespace vlsm
