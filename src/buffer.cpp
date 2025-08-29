#include "buffer.h"
#include <faiss/IndexIVF.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/IndexFlat.h>

namespace vlsm {

Buffer::Buffer(int d, int capacity)
    : d_(d), capacity_(capacity), count_(0),
      data_(d * capacity) {
    sq_ = std::make_unique<faiss::IndexScalarQuantizer>(
              d, faiss::ScalarQuantizer::QT_8bit);
    sq_->train(0, nullptr); // 空训练，后续再训
}

void Buffer::add(const float* vec) {
    std::memcpy(data_.data() + count_ * d_, vec, sizeof(float) * d_);
}

void Buffer::search(const float* q, int k,
                    float* distances, int64_t* labels) const {
    if (ivf_) {          // 已经落盘，用 ivf 查
        ivf_->search(1, q, k, distances, labels);
    } else {             // 仍在缓冲区，用 SQ 查
        sq_->search(1, q, k, distances, labels);
    }
}

void Buffer::build_ivf() {
    // TODO
    // // 1. 收集数据
    // std::vector<float> data(count_ * d_);
    // std::memcpy(data_.data(), count_ * d_, data.data());

    // // 2. 训练
    // faiss::IndexFlatL2 coarse(d_);
    // int nlist = std::max(1, int(count_ / 256));
    // auto ivf = new faiss::IndexIVF(
    //                &coarse, d_, nlist,
    //                new faiss::ScalarQuantizer(d_, faiss::QT_4bit),
    //                faiss::METRIC_L2);
    // ivf->train(count_, data.data());
    // ivf->add(count_, data.data());
    // ivf_.reset(ivf);
}


void Buffer::reset() {
    count_ = 0;
    ivf_.reset();
}

faiss::Index* Buffer::ivf_segment() const { return ivf_.get(); }

}  // namespace vlsm