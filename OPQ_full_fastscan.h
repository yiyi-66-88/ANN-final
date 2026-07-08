#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>

class OPQFullFastScanIndex {
public:
    size_t base_number = 0;
    size_t vecdim = 0;
    size_t M = 8;
    size_t K = 256;
    size_t sub_dim = 12;

    std::vector<float> R;              // vecdim x vecdim, original -> rotated
    std::vector<float> codebooks;      // M x K x sub_dim
    std::vector<uint8_t> codes_soa;    // M x base_number
    std::vector<uint8_t> codes_fast;   // block layout: block x M x 16

    bool trained = false;

    void train(
        const float* base,
        size_t n,
        size_t d,
        size_t train_limit = 8000,
        size_t opq_iters = 2,
        size_t pq_iters = 2
    ) {
        base_number = n;
        vecdim = d;
        sub_dim = vecdim / M;

        if (vecdim % M != 0) {
            std::cerr << "vecdim must be divisible by M" << std::endl;
            std::exit(1);
        }

        size_t train_n = std::min(train_limit, base_number);

        R.assign(vecdim * vecdim, 0.0f);
        for (size_t i = 0; i < vecdim; ++i) {
            R[i * vecdim + i] = 1.0f;
        }

        std::vector<float> train_x(train_n * vecdim);
        for (size_t i = 0; i < train_n; ++i) {
            const float* src = base + i * vecdim;
            float* dst = train_x.data() + i * vecdim;
            for (size_t j = 0; j < vecdim; ++j) {
                dst[j] = src[j];
            }
        }

        std::vector<float> rotated_train(train_n * vecdim);
        std::vector<uint8_t> train_codes(train_n * M);
        std::vector<float> reconstructed(train_n * vecdim);

        std::cout << "[OPQ-Full] train_n=" << train_n
                  << ", opq_iters=" << opq_iters
                  << ", pq_iters=" << pq_iters << std::endl;

        for (size_t iter = 0; iter < opq_iters; ++iter) {
            std::cout << "[OPQ-Full] OPQ iteration " << iter + 1
                      << " / " << opq_iters << std::endl;

            rotate_dataset(train_x.data(), rotated_train.data(), train_n);

            train_pq_codebooks(
                rotated_train.data(),
                train_n,
                pq_iters
            );

            assign_codes(
                rotated_train.data(),
                train_n,
                train_codes.data()
            );

            reconstruct_from_codes(
                train_codes.data(),
                train_n,
                reconstructed.data()
            );

            update_rotation_by_procrustes(
                train_x.data(),
                reconstructed.data(),
                train_n
            );
        }

        std::cout << "[OPQ-Full] final PQ training on learned rotation..." << std::endl;

        rotate_dataset(train_x.data(), rotated_train.data(), train_n);

        train_pq_codebooks(
            rotated_train.data(),
            train_n,
            pq_iters
        );

        std::cout << "[OPQ-Full] encoding full base..." << std::endl;

        codes_soa.assign(M * base_number, 0);
        codes_fast.assign(((base_number + 15) / 16) * M * 16, 0);

        const size_t block = 2048;
        std::vector<float> rotated_block(block * vecdim);

        for (size_t start = 0; start < base_number; start += block) {
            size_t cur = std::min(block, base_number - start);

            rotate_dataset(
                base + start * vecdim,
                rotated_block.data(),
                cur
            );

            std::vector<uint8_t> tmp_codes(cur * M);
            assign_codes(
                rotated_block.data(),
                cur,
                tmp_codes.data()
            );

            for (size_t i = 0; i < cur; ++i) {
                size_t global_id = start + i;
                for (size_t m = 0; m < M; ++m) {
                    codes_soa[m * base_number + global_id] =
                        tmp_codes[i * M + m];
                }
            }
        }

        build_fastscan_layout();

        trained = true;
    }

    std::vector<uint32_t> search(
        const float* base,
        const float* query,
        size_t k,
        size_t p
    ) const {
        if (!trained) {
            std::cerr << "OPQFullFastScanIndex is not trained." << std::endl;
            std::exit(1);
        }

        size_t actual_p = (p < 600) ? 600 : p;

        std::vector<float> q_rot(vecdim);
        rotate_vector(query, q_rot.data());

        float lut[8][256];
        float min_lut = std::numeric_limits<float>::max();
        float max_lut = std::numeric_limits<float>::lowest();

        for (size_t m = 0; m < M; ++m) {
            const float* q_sub = q_rot.data() + m * sub_dim;
            const float* cb = codebooks.data() + m * K * sub_dim;

            for (size_t c = 0; c < K; ++c) {
                const float* cent = cb + c * sub_dim;
                float dot = 0.0f;

                for (size_t d = 0; d < sub_dim; ++d) {
                    dot += q_sub[d] * cent[d];
                }

                float dist = -dot;
                lut[m][c] = dist;

                if (dist < min_lut) min_lut = dist;
                if (dist > max_lut) max_lut = dist;
            }
        }

        uint8_t lut_u8[8][256];
        float scale = (max_lut - min_lut == 0.0f)
                    ? 1.0f
                    : 255.0f / (max_lut - min_lut);

        for (size_t m = 0; m < M; ++m) {
            for (size_t c = 0; c < K; ++c) {
                float v = (lut[m][c] - min_lut) * scale;
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
                lut_u8[m][c] = static_cast<uint8_t>(v);
            }
        }

        struct CoarseNode {
            uint32_t dist;
            uint32_t id;
        };

        std::vector<CoarseNode> buffer;
        buffer.reserve(actual_p * 2);

        uint32_t threshold = std::numeric_limits<uint32_t>::max();
        size_t num_blocks = base_number / 16;

        for (size_t b = 0; b < num_blocks; ++b) {
            const uint8_t* block_ptr = codes_fast.data() + b * M * 16;
            uint32_t dists[16] = {0};

            for (size_t m = 0; m < M; ++m) {
                const uint8_t* m_ptr = block_ptr + m * 16;
                const uint8_t* lut_m = lut_u8[m];

                dists[0]  += lut_m[m_ptr[0]];
                dists[1]  += lut_m[m_ptr[1]];
                dists[2]  += lut_m[m_ptr[2]];
                dists[3]  += lut_m[m_ptr[3]];
                dists[4]  += lut_m[m_ptr[4]];
                dists[5]  += lut_m[m_ptr[5]];
                dists[6]  += lut_m[m_ptr[6]];
                dists[7]  += lut_m[m_ptr[7]];
                dists[8]  += lut_m[m_ptr[8]];
                dists[9]  += lut_m[m_ptr[9]];
                dists[10] += lut_m[m_ptr[10]];
                dists[11] += lut_m[m_ptr[11]];
                dists[12] += lut_m[m_ptr[12]];
                dists[13] += lut_m[m_ptr[13]];
                dists[14] += lut_m[m_ptr[14]];
                dists[15] += lut_m[m_ptr[15]];
            }

            uint32_t base_id = static_cast<uint32_t>(b * 16);

            for (size_t t = 0; t < 16; ++t) {
                if (dists[t] < threshold) {
                    buffer.push_back({dists[t], base_id + static_cast<uint32_t>(t)});
                }
            }

            if (buffer.size() >= actual_p * 2) {
                std::nth_element(
                    buffer.begin(),
                    buffer.begin() + actual_p,
                    buffer.end(),
                    [](const CoarseNode& a, const CoarseNode& b) {
                        return a.dist < b.dist;
                    }
                );

                buffer.resize(actual_p);
                threshold = buffer.back().dist;
            }
        }

        for (size_t i = num_blocks * 16; i < base_number; ++i) {
            uint32_t dist = 0;

            for (size_t m = 0; m < M; ++m) {
                uint8_t code = codes_soa[m * base_number + i];
                dist += lut_u8[m][code];
            }

            if (dist < threshold) {
                buffer.push_back({dist, static_cast<uint32_t>(i)});
            }
        }

        if (buffer.size() > actual_p) {
            std::nth_element(
                buffer.begin(),
                buffer.begin() + actual_p,
                buffer.end(),
                [](const CoarseNode& a, const CoarseNode& b) {
                    return a.dist < b.dist;
                }
            );

            buffer.resize(actual_p);
        }

        struct FineNode {
            float dist;
            uint32_t id;
        };

        std::vector<FineNode> fine;
        fine.reserve(buffer.size());

        for (const auto& item : buffer) {
            const float* x = base + static_cast<size_t>(item.id) * vecdim;
            float dot = 0.0f;

            for (size_t d = 0; d < vecdim; ++d) {
                dot += query[d] * x[d];
            }

            fine.push_back({-dot, item.id});
        }

        if (fine.size() > k) {
            std::nth_element(
                fine.begin(),
                fine.begin() + k,
                fine.end(),
                [](const FineNode& a, const FineNode& b) {
                    return a.dist < b.dist;
                }
            );

            fine.resize(k);
        }

        std::sort(
            fine.begin(),
            fine.end(),
            [](const FineNode& a, const FineNode& b) {
                return a.dist < b.dist;
            }
        );

        std::vector<uint32_t> result;
        result.reserve(k);

        for (const auto& item : fine) {
            result.push_back(item.id);
        }

        return result;
    }

private:
    void rotate_vector(const float* src, float* dst) const {
        for (size_t j = 0; j < vecdim; ++j) {
            float s = 0.0f;
            for (size_t i = 0; i < vecdim; ++i) {
                s += src[i] * R[i * vecdim + j];
            }
            dst[j] = s;
        }
    }

    void rotate_dataset(const float* src, float* dst, size_t n) const {
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            rotate_vector(
                src + i * vecdim,
                dst + i * vecdim
            );
        }
    }

    void train_pq_codebooks(
        const float* data,
        size_t n,
        size_t pq_iters
    ) {
        codebooks.assign(M * K * sub_dim, 0.0f);

        for (size_t m = 0; m < M; ++m) {
            float* cb = codebooks.data() + m * K * sub_dim;

            for (size_t c = 0; c < K; ++c) {
                size_t idx = (c * 131 + m * 17) % n;
                const float* x = data + idx * vecdim + m * sub_dim;

                for (size_t d = 0; d < sub_dim; ++d) {
                    cb[c * sub_dim + d] = x[d];
                }
            }

            std::vector<uint32_t> assign(n, 0);
            std::vector<float> new_cb(K * sub_dim, 0.0f);
            std::vector<size_t> counts(K, 0);

            for (size_t iter = 0; iter < pq_iters; ++iter) {
                std::fill(new_cb.begin(), new_cb.end(), 0.0f);
                std::fill(counts.begin(), counts.end(), 0);

                #pragma omp parallel
                {
                    std::vector<float> local_cb(K * sub_dim, 0.0f);
                    std::vector<size_t> local_counts(K, 0);

                    #pragma omp for
                    for (size_t i = 0; i < n; ++i) {
                        const float* x = data + i * vecdim + m * sub_dim;

                        float best_dist = std::numeric_limits<float>::max();
                        size_t best_c = 0;

                        for (size_t c = 0; c < K; ++c) {
                            const float* cent = cb + c * sub_dim;
                            float dist = 0.0f;

                            for (size_t d = 0; d < sub_dim; ++d) {
                                float diff = x[d] - cent[d];
                                dist += diff * diff;
                            }

                            if (dist < best_dist) {
                                best_dist = dist;
                                best_c = c;
                            }
                        }

                        assign[i] = static_cast<uint32_t>(best_c);

                        for (size_t d = 0; d < sub_dim; ++d) {
                            local_cb[best_c * sub_dim + d] += x[d];
                        }

                        local_counts[best_c]++;
                    }

                    #pragma omp critical
                    {
                        for (size_t c = 0; c < K; ++c) {
                            counts[c] += local_counts[c];

                            for (size_t d = 0; d < sub_dim; ++d) {
                                new_cb[c * sub_dim + d] += local_cb[c * sub_dim + d];
                            }
                        }
                    }
                }

                for (size_t c = 0; c < K; ++c) {
                    if (counts[c] > 0) {
                        for (size_t d = 0; d < sub_dim; ++d) {
                            cb[c * sub_dim + d] =
                                new_cb[c * sub_dim + d] /
                                static_cast<float>(counts[c]);
                        }
                    }
                }
            }
        }
    }

    void assign_codes(
        const float* data,
        size_t n,
        uint8_t* out_codes
    ) const {
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            for (size_t m = 0; m < M; ++m) {
                const float* x = data + i * vecdim + m * sub_dim;
                const float* cb = codebooks.data() + m * K * sub_dim;

                float best_dist = std::numeric_limits<float>::max();
                size_t best_c = 0;

                for (size_t c = 0; c < K; ++c) {
                    const float* cent = cb + c * sub_dim;
                    float dist = 0.0f;

                    for (size_t d = 0; d < sub_dim; ++d) {
                        float diff = x[d] - cent[d];
                        dist += diff * diff;
                    }

                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }

                out_codes[i * M + m] = static_cast<uint8_t>(best_c);
            }
        }
    }

    void reconstruct_from_codes(
        const uint8_t* in_codes,
        size_t n,
        float* out_recon
    ) const {
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            float* y = out_recon + i * vecdim;

            for (size_t m = 0; m < M; ++m) {
                uint8_t code = in_codes[i * M + m];
                const float* cent =
                    codebooks.data() + (m * K + code) * sub_dim;

                for (size_t d = 0; d < sub_dim; ++d) {
                    y[m * sub_dim + d] = cent[d];
                }
            }
        }
    }

    void update_rotation_by_procrustes(
        const float* original,
        const float* reconstructed_rot,
        size_t n
    ) {
        std::vector<float> A(vecdim * vecdim, 0.0f);

        for (size_t i = 0; i < n; ++i) {
            const float* x = original + i * vecdim;
            const float* y = reconstructed_rot + i * vecdim;

            for (size_t r = 0; r < vecdim; ++r) {
                float xr = x[r];

                for (size_t c = 0; c < vecdim; ++c) {
                    A[r * vecdim + c] += xr * y[c];
                }
            }
        }

        polar_decomposition(A, R);
    }

    void polar_decomposition(
        const std::vector<float>& A,
        std::vector<float>& out_R
    ) const {
        const size_t D = vecdim;
        std::vector<float> X(A);
        std::vector<float> XtX(D * D, 0.0f);
        std::vector<float> B(D * D, 0.0f);
        std::vector<float> Xnew(D * D, 0.0f);

        double frob = 0.0;
        for (float v : X) {
            frob += static_cast<double>(v) * static_cast<double>(v);
        }
        frob = std::sqrt(frob);

        if (frob < 1e-12) {
            return;
        }

        for (float& v : X) {
            v = static_cast<float>(v / frob);
        }

        for (size_t iter = 0; iter < 12; ++iter) {
            std::fill(XtX.begin(), XtX.end(), 0.0f);

            for (size_t i = 0; i < D; ++i) {
                for (size_t k = 0; k < D; ++k) {
                    float xik = X[k * D + i];

                    for (size_t j = 0; j < D; ++j) {
                        XtX[i * D + j] += xik * X[k * D + j];
                    }
                }
            }

            std::fill(B.begin(), B.end(), 0.0f);

            for (size_t i = 0; i < D; ++i) {
                for (size_t j = 0; j < D; ++j) {
                    B[i * D + j] = -XtX[i * D + j];
                }
                B[i * D + i] += 3.0f;
            }

            std::fill(Xnew.begin(), Xnew.end(), 0.0f);

            for (size_t i = 0; i < D; ++i) {
                for (size_t k = 0; k < D; ++k) {
                    float xik = X[i * D + k];

                    for (size_t j = 0; j < D; ++j) {
                        Xnew[i * D + j] += 0.5f * xik * B[k * D + j];
                    }
                }
            }

            X.swap(Xnew);
        }

        orthonormalize_columns(X);

        bool ok = true;
        for (float v : X) {
            if (!std::isfinite(v)) {
                ok = false;
                break;
            }
        }

        if (ok) {
            out_R = X;
        }
    }

    void orthonormalize_columns(std::vector<float>& mat) const {
        const size_t D = vecdim;

        for (size_t j = 0; j < D; ++j) {
            for (size_t prev = 0; prev < j; ++prev) {
                float dot = 0.0f;

                for (size_t r = 0; r < D; ++r) {
                    dot += mat[r * D + j] * mat[r * D + prev];
                }

                for (size_t r = 0; r < D; ++r) {
                    mat[r * D + j] -= dot * mat[r * D + prev];
                }
            }

            float norm = 0.0f;
            for (size_t r = 0; r < D; ++r) {
                norm += mat[r * D + j] * mat[r * D + j];
            }

            norm = std::sqrt(norm);

            if (norm < 1e-6f) {
                for (size_t r = 0; r < D; ++r) {
                    mat[r * D + j] = 0.0f;
                }
                mat[j * D + j] = 1.0f;
            } else {
                for (size_t r = 0; r < D; ++r) {
                    mat[r * D + j] /= norm;
                }
            }
        }
    }

    void build_fastscan_layout() {
        size_t num_blocks = (base_number + 15) / 16;

        std::fill(codes_fast.begin(), codes_fast.end(), 0);

        #pragma omp parallel for
        for (size_t b = 0; b < num_blocks; ++b) {
            for (size_t m = 0; m < M; ++m) {
                for (size_t t = 0; t < 16; ++t) {
                    size_t id = b * 16 + t;

                    if (id < base_number) {
                        codes_fast[b * M * 16 + m * 16 + t] =
                            codes_soa[m * base_number + id];
                    }
                }
            }
        }
    }
};
