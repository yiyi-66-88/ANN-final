#pragma once
#include <queue>

#include <arm_neon.h>
#include <queue>
#include <algorithm>
using namespace std;

struct simd8float32 {
    float32x4x2_t data;

    simd8float32() = default;
    explicit simd8float32(const float* x)
        : data{vld1q_f32(x), vld1q_f32(x + 4)} {}

    simd8float32 operator*(const simd8float32& other) const {
        simd8float32 res;
        res.data.val[0] = vmulq_f32(this->data.val[0], other.data.val[0]);
        res.data.val[1] = vmulq_f32(this->data.val[1], other.data.val[1]);
        return res;
    }

    simd8float32 operator+(const simd8float32& other) const {
        simd8float32 res;
        res.data.val[0] = vaddq_f32(this->data.val[0], other.data.val[0]);
        res.data.val[1] = vaddq_f32(this->data.val[1], other.data.val[1]);
        return res;
    }

    void zero() {
        data.val[0] = vdupq_n_f32(0.0f);
        data.val[1] = vdupq_n_f32(0.0f);
    }

    float horizontal_sum() const {
        float sum0 = vaddvq_f32(data.val[0]);
        float sum1 = vaddvq_f32(data.val[1]);
        return sum0 + sum1;
    }
};