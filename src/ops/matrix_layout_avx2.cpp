// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/matrix_layout_avx2.hpp"
#include "tenuon/ops/matrix_layout.cuh"

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

inline void transpose_4x4_pd(
    const double* row0,
    const double* row1,
    const double* row2,
    const double* row3,
    double* col0,
    double* col1,
    double* col2,
    double* col3) noexcept {
    const __m256d r0 = _mm256_loadu_pd(row0);
    const __m256d r1 = _mm256_loadu_pd(row1);
    const __m256d r2 = _mm256_loadu_pd(row2);
    const __m256d r3 = _mm256_loadu_pd(row3);

    const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d t3 = _mm256_unpackhi_pd(r2, r3);

    _mm256_storeu_pd(col0, _mm256_permute2f128_pd(t0, t2, 0x20));
    _mm256_storeu_pd(col1, _mm256_permute2f128_pd(t1, t3, 0x20));
    _mm256_storeu_pd(col2, _mm256_permute2f128_pd(t0, t2, 0x31));
    _mm256_storeu_pd(col3, _mm256_permute2f128_pd(t1, t3, 0x31));
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

void matrix_copy_layout_cpu_avx2(
    tenuon::core::MatrixView<const double> src,
    tenuon::core::MatrixView<double> dst,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    matrix_copy_layout_cpu<double>(src, dst, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index rows = src.rows;
    const tenuon::core::Index cols = src.cols;
    validate_matrix_layout_shape(dst, "out", rows, cols);
    if (rows <= 0 || cols <= 0) {
        return;
    }
    validate_const_matrix_layout_shape(src, "src", rows, cols);
    if (is_identical_matrix_view(src, dst)) {
        return;
    }
    validate_matrix_copy_overlap(src, dst);
    if (src.layout == dst.layout) {
        matrix_copy_layout_cpu<double>(src, dst, num_threads);
        return;
    }

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const bool row_to_col =
        (src.layout == tenuon::core::Layout::RowMajor) &&
        (dst.layout == tenuon::core::Layout::ColMajor);

    if (row_to_col) {
        // Partition across destination column blocks so each thread writes disjoint
        // contiguous column pages (kTileC=16, kTileR=64).
        constexpr tenuon::core::Index kTileC = 16;
        constexpr tenuon::core::Index kTileR = 64;
        const tenuon::core::Index n_col_tiles = (cols + kTileC - 1) / kTileC;
        const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_col_tiles > 1);
        auto run_col_tile = [&](tenuon::core::Index ct) {
            const tenuon::core::Index c0 = ct * kTileC;
            const tenuon::core::Index c1 = (c0 + kTileC < cols) ? (c0 + kTileC) : cols;
            const tenuon::core::Index c_end4 = c0 + ((c1 - c0) / 4) * 4;
            for (tenuon::core::Index r0 = 0; r0 < rows; r0 += kTileR) {
                const tenuon::core::Index r1 = (r0 + kTileR < rows) ? (r0 + kTileR) : rows;
                const tenuon::core::Index r_end4 = r0 + ((r1 - r0) / 4) * 4;
                for (tenuon::core::Index c = c0; c < c_end4; c += 4) {
                    for (tenuon::core::Index r = r0; r < r_end4; r += 4) {
                        const std::size_t sld = static_cast<std::size_t>(src.ld);
                        const std::size_t dld = static_cast<std::size_t>(dst.ld);
                        transpose_4x4_pd(
                            src.ptr + static_cast<std::size_t>(r + 0) * sld + c,
                            src.ptr + static_cast<std::size_t>(r + 1) * sld + c,
                            src.ptr + static_cast<std::size_t>(r + 2) * sld + c,
                            src.ptr + static_cast<std::size_t>(r + 3) * sld + c,
                            dst.ptr + static_cast<std::size_t>(c + 0) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 1) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 2) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 3) * dld + r);
                    }
                    for (tenuon::core::Index cc = c; cc < c + 4; ++cc) {
                        for (tenuon::core::Index r = r_end4; r < r1; ++r) {
                            dst.ptr[dst.offset(r, cc)] = src.ptr[src.offset(r, cc)];
                        }
                    }
                }
                for (tenuon::core::Index c = c_end4; c < c1; ++c) {
                    for (tenuon::core::Index r = r0; r < r1; ++r) {
                        dst.ptr[dst.offset(r, c)] = src.ptr[src.offset(r, c)];
                    }
                }
            }
        };
        if (!run_par) {
            for (tenuon::core::Index ct = 0; ct < n_col_tiles; ++ct) {
                run_col_tile(ct);
            }
        } else {
            tenuon::core::parallel_for(
                n_col_tiles, num_threads, run_col_tile, tenuon::core::CpuSchedule::Static);
        }
    } else {
        // Mirror symmetrically for col_to_row: disjoint destination row blocks.
        constexpr tenuon::core::Index kTileR = 16;
        constexpr tenuon::core::Index kTileC = 64;
        const tenuon::core::Index n_row_tiles = (rows + kTileR - 1) / kTileR;
        const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_row_tiles > 1);
        auto run_row_tile = [&](tenuon::core::Index rt) {
            const tenuon::core::Index r0 = rt * kTileR;
            const tenuon::core::Index r1 = (r0 + kTileR < rows) ? (r0 + kTileR) : rows;
            const tenuon::core::Index r_end4 = r0 + ((r1 - r0) / 4) * 4;
            for (tenuon::core::Index c0 = 0; c0 < cols; c0 += kTileC) {
                const tenuon::core::Index c1 = (c0 + kTileC < cols) ? (c0 + kTileC) : cols;
                const tenuon::core::Index c_end4 = c0 + ((c1 - c0) / 4) * 4;
                for (tenuon::core::Index r = r0; r < r_end4; r += 4) {
                    for (tenuon::core::Index c = c0; c < c_end4; c += 4) {
                        const std::size_t sld = static_cast<std::size_t>(src.ld);
                        const std::size_t dld = static_cast<std::size_t>(dst.ld);
                        transpose_4x4_pd(
                            src.ptr + static_cast<std::size_t>(c + 0) * sld + r,
                            src.ptr + static_cast<std::size_t>(c + 1) * sld + r,
                            src.ptr + static_cast<std::size_t>(c + 2) * sld + r,
                            src.ptr + static_cast<std::size_t>(c + 3) * sld + r,
                            dst.ptr + static_cast<std::size_t>(r + 0) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 1) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 2) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 3) * dld + c);
                    }
                    for (tenuon::core::Index rr = r; rr < r + 4; ++rr) {
                        for (tenuon::core::Index c = c_end4; c < c1; ++c) {
                            dst.ptr[dst.offset(rr, c)] = src.ptr[src.offset(rr, c)];
                        }
                    }
                }
                for (tenuon::core::Index r = r_end4; r < r1; ++r) {
                    for (tenuon::core::Index c = c0; c < c1; ++c) {
                        dst.ptr[dst.offset(r, c)] = src.ptr[src.offset(r, c)];
                    }
                }
            }
        };
        if (!run_par) {
            for (tenuon::core::Index rt = 0; rt < n_row_tiles; ++rt) {
                run_row_tile(rt);
            }
        } else {
            tenuon::core::parallel_for(
                n_row_tiles, num_threads, run_row_tile, tenuon::core::CpuSchedule::Static);
        }
    }
#endif
}

void matrix_add_layout_cpu_avx2(
    tenuon::core::MatrixView<const double> a,
    tenuon::core::MatrixView<const double> b,
    tenuon::core::MatrixView<double> dst,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    matrix_add_layout_cpu<double>(a, b, dst, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index rows = a.rows;
    const tenuon::core::Index cols = a.cols;
    validate_matrix_layout_shape(dst, "out", rows, cols);
    validate_const_matrix_layout_shape(b, "b", rows, cols);
    if (rows <= 0 || cols <= 0) {
        return;
    }
    validate_const_matrix_layout_shape(a, "a", rows, cols);
    validate_matrix_add_overlap(a, b, dst);

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (a.layout == dst.layout && b.layout == dst.layout) {
        constexpr std::size_t kChunkElems = 32768U;
        const double* a_ptr = a.ptr;
        const double* b_ptr = b.ptr;
        double* d_ptr = dst.ptr;
        auto run_span = [&](const double* pa, const double* pb, double* pd, std::size_t begin, std::size_t end) {
            std::size_t idx = begin;
            for (; idx + 4U <= end; idx += 4U) {
                const __m256d va = _mm256_loadu_pd(pa + idx);
                const __m256d vb = _mm256_loadu_pd(pb + idx);
                _mm256_storeu_pd(pd + idx, _mm256_add_pd(va, vb));
            }
            for (; idx < end; ++idx) {
                pd[idx] = pa[idx] + pb[idx];
            }
        };
        if (is_compact_matrix(a) && is_compact_matrix(b) && is_compact_matrix(dst)) {
            const tenuon::core::Index n_chunks =
                static_cast<tenuon::core::Index>((total + kChunkElems - 1U) / kChunkElems);
            if (num_threads == 1 || total < kChunkElems) {
                run_span(a_ptr, b_ptr, d_ptr, 0U, total);
                return;
            }
            tenuon::core::parallel_for(n_chunks, num_threads, [&](tenuon::core::Index chunk_idx) {
                const std::size_t begin = static_cast<std::size_t>(chunk_idx) * kChunkElems;
                const std::size_t end =
                    (begin + kChunkElems <= total) ? (begin + kChunkElems) : total;
                run_span(a_ptr, b_ptr, d_ptr, begin, end);
            });
            return;
        }
        const tenuon::core::Index outer =
            (dst.layout == tenuon::core::Layout::RowMajor) ? rows : cols;
        const tenuon::core::Index inner =
            (dst.layout == tenuon::core::Layout::RowMajor) ? cols : rows;
        const std::size_t ald = static_cast<std::size_t>(a.ld);
        const std::size_t bld = static_cast<std::size_t>(b.ld);
        const std::size_t dld = static_cast<std::size_t>(dst.ld);
        const std::size_t inner_sz = static_cast<std::size_t>(inner);
        auto run_line = [&](tenuon::core::Index o) {
            run_span(
                a_ptr + static_cast<std::size_t>(o) * ald,
                b_ptr + static_cast<std::size_t>(o) * bld,
                d_ptr + static_cast<std::size_t>(o) * dld,
                0U,
                inner_sz);
        };
        if (num_threads == 1 || total < kChunkElems || outer <= 1) {
            for (tenuon::core::Index o = 0; o < outer; ++o) {
                run_line(o);
            }
            return;
        }
        tenuon::core::parallel_for(outer, num_threads, run_line);
        return;
    }

    const bool both_row_to_col =
        (a.layout == tenuon::core::Layout::RowMajor) &&
        (b.layout == tenuon::core::Layout::RowMajor) &&
        (dst.layout == tenuon::core::Layout::ColMajor);
    const bool both_col_to_row =
        (a.layout == tenuon::core::Layout::ColMajor) &&
        (b.layout == tenuon::core::Layout::ColMajor) &&
        (dst.layout == tenuon::core::Layout::RowMajor);

    if (both_row_to_col) {
        constexpr tenuon::core::Index kTileC = 16;
        constexpr tenuon::core::Index kTileR = 64;
        const tenuon::core::Index n_col_tiles = (cols + kTileC - 1) / kTileC;
        const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_col_tiles > 1);
        auto run_col_tile = [&](tenuon::core::Index ct) {
            const tenuon::core::Index c0 = ct * kTileC;
            const tenuon::core::Index c1 = (c0 + kTileC < cols) ? (c0 + kTileC) : cols;
            const tenuon::core::Index c_end4 = c0 + ((c1 - c0) / 4) * 4;
            alignas(32) double s0[4], s1[4], s2[4], s3[4];
            for (tenuon::core::Index r0 = 0; r0 < rows; r0 += kTileR) {
                const tenuon::core::Index r1 = (r0 + kTileR < rows) ? (r0 + kTileR) : rows;
                const tenuon::core::Index r_end4 = r0 + ((r1 - r0) / 4) * 4;
                for (tenuon::core::Index c = c0; c < c_end4; c += 4) {
                    for (tenuon::core::Index r = r0; r < r_end4; r += 4) {
                        const std::size_t ald = static_cast<std::size_t>(a.ld);
                        const std::size_t bld = static_cast<std::size_t>(b.ld);
                        const std::size_t dld = static_cast<std::size_t>(dst.ld);
                        const std::size_t ao0 = static_cast<std::size_t>(r + 0) * ald + c;
                        const std::size_t ao1 = static_cast<std::size_t>(r + 1) * ald + c;
                        const std::size_t ao2 = static_cast<std::size_t>(r + 2) * ald + c;
                        const std::size_t ao3 = static_cast<std::size_t>(r + 3) * ald + c;
                        const std::size_t bo0 = static_cast<std::size_t>(r + 0) * bld + c;
                        const std::size_t bo1 = static_cast<std::size_t>(r + 1) * bld + c;
                        const std::size_t bo2 = static_cast<std::size_t>(r + 2) * bld + c;
                        const std::size_t bo3 = static_cast<std::size_t>(r + 3) * bld + c;
                        _mm256_store_pd(s0, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao0), _mm256_loadu_pd(b.ptr + bo0)));
                        _mm256_store_pd(s1, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao1), _mm256_loadu_pd(b.ptr + bo1)));
                        _mm256_store_pd(s2, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao2), _mm256_loadu_pd(b.ptr + bo2)));
                        _mm256_store_pd(s3, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao3), _mm256_loadu_pd(b.ptr + bo3)));
                        transpose_4x4_pd(
                            s0, s1, s2, s3,
                            dst.ptr + static_cast<std::size_t>(c + 0) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 1) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 2) * dld + r,
                            dst.ptr + static_cast<std::size_t>(c + 3) * dld + r);
                    }
                    for (tenuon::core::Index cc = c; cc < c + 4; ++cc) {
                        for (tenuon::core::Index r = r_end4; r < r1; ++r) {
                            dst.ptr[dst.offset(r, cc)] = a.ptr[a.offset(r, cc)] + b.ptr[b.offset(r, cc)];
                        }
                    }
                }
                for (tenuon::core::Index c = c_end4; c < c1; ++c) {
                    for (tenuon::core::Index r = r0; r < r1; ++r) {
                        dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                    }
                }
            }
        };
        if (!run_par) {
            for (tenuon::core::Index ct = 0; ct < n_col_tiles; ++ct) {
                run_col_tile(ct);
            }
        } else {
            tenuon::core::parallel_for(
                n_col_tiles, num_threads, run_col_tile, tenuon::core::CpuSchedule::Static);
        }
        return;
    }
    if (both_col_to_row) {
        constexpr tenuon::core::Index kTileR = 16;
        constexpr tenuon::core::Index kTileC = 64;
        const tenuon::core::Index n_row_tiles = (rows + kTileR - 1) / kTileR;
        const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_row_tiles > 1);
        auto run_row_tile = [&](tenuon::core::Index rt) {
            const tenuon::core::Index r0 = rt * kTileR;
            const tenuon::core::Index r1 = (r0 + kTileR < rows) ? (r0 + kTileR) : rows;
            const tenuon::core::Index r_end4 = r0 + ((r1 - r0) / 4) * 4;
            alignas(32) double s0[4], s1[4], s2[4], s3[4];
            for (tenuon::core::Index c0 = 0; c0 < cols; c0 += kTileC) {
                const tenuon::core::Index c1 = (c0 + kTileC < cols) ? (c0 + kTileC) : cols;
                const tenuon::core::Index c_end4 = c0 + ((c1 - c0) / 4) * 4;
                for (tenuon::core::Index r = r0; r < r_end4; r += 4) {
                    for (tenuon::core::Index c = c0; c < c_end4; c += 4) {
                        const std::size_t ald = static_cast<std::size_t>(a.ld);
                        const std::size_t bld = static_cast<std::size_t>(b.ld);
                        const std::size_t dld = static_cast<std::size_t>(dst.ld);
                        const std::size_t ao0 = static_cast<std::size_t>(c + 0) * ald + r;
                        const std::size_t ao1 = static_cast<std::size_t>(c + 1) * ald + r;
                        const std::size_t ao2 = static_cast<std::size_t>(c + 2) * ald + r;
                        const std::size_t ao3 = static_cast<std::size_t>(c + 3) * ald + r;
                        const std::size_t bo0 = static_cast<std::size_t>(c + 0) * bld + r;
                        const std::size_t bo1 = static_cast<std::size_t>(c + 1) * bld + r;
                        const std::size_t bo2 = static_cast<std::size_t>(c + 2) * bld + r;
                        const std::size_t bo3 = static_cast<std::size_t>(c + 3) * bld + r;
                        _mm256_store_pd(s0, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao0), _mm256_loadu_pd(b.ptr + bo0)));
                        _mm256_store_pd(s1, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao1), _mm256_loadu_pd(b.ptr + bo1)));
                        _mm256_store_pd(s2, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao2), _mm256_loadu_pd(b.ptr + bo2)));
                        _mm256_store_pd(s3, _mm256_add_pd(_mm256_loadu_pd(a.ptr + ao3), _mm256_loadu_pd(b.ptr + bo3)));
                        transpose_4x4_pd(
                            s0, s1, s2, s3,
                            dst.ptr + static_cast<std::size_t>(r + 0) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 1) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 2) * dld + c,
                            dst.ptr + static_cast<std::size_t>(r + 3) * dld + c);
                    }
                    for (tenuon::core::Index rr = r; rr < r + 4; ++rr) {
                        for (tenuon::core::Index c = c_end4; c < c1; ++c) {
                            dst.ptr[dst.offset(rr, c)] = a.ptr[a.offset(rr, c)] + b.ptr[b.offset(rr, c)];
                        }
                    }
                }
                for (tenuon::core::Index r = r_end4; r < r1; ++r) {
                    for (tenuon::core::Index c = c0; c < c1; ++c) {
                        dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                    }
                }
            }
        };
        if (!run_par) {
            for (tenuon::core::Index rt = 0; rt < n_row_tiles; ++rt) {
                run_row_tile(rt);
            }
        } else {
            tenuon::core::parallel_for(
                n_row_tiles, num_threads, run_row_tile, tenuon::core::CpuSchedule::Static);
        }
        return;
    }

    constexpr tenuon::core::Index kTile = 32;
    const tenuon::core::Index n_row_tiles = (rows + kTile - 1) / kTile;
    const tenuon::core::Index n_col_tiles = (cols + kTile - 1) / kTile;
    const tenuon::core::Index n_tiles = n_row_tiles * n_col_tiles;
    const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_tiles > 1);
    auto run_tile = [&](tenuon::core::Index tile_id) {
        const tenuon::core::Index rt = tile_id / n_col_tiles;
        const tenuon::core::Index ct = tile_id % n_col_tiles;
        const tenuon::core::Index r0 = rt * kTile;
        const tenuon::core::Index c0 = ct * kTile;
        const tenuon::core::Index r1 = (r0 + kTile < rows) ? (r0 + kTile) : rows;
        const tenuon::core::Index c1 = (c0 + kTile < cols) ? (c0 + kTile) : cols;
        if (dst.layout == tenuon::core::Layout::ColMajor) {
            for (tenuon::core::Index c = c0; c < c1; ++c) {
                for (tenuon::core::Index r = r0; r < r1; ++r) {
                    dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                }
            }
        } else {
            for (tenuon::core::Index r = r0; r < r1; ++r) {
                for (tenuon::core::Index c = c0; c < c1; ++c) {
                    dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                }
            }
        }
    };

    if (!run_par) {
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        tenuon::core::parallel_for(n_tiles, num_threads, run_tile, tenuon::core::CpuSchedule::Static);
    }
#endif
}

}  // namespace tenuon::ops::detail
