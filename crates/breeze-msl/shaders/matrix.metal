#include <metal_stdlib>
using namespace metal;

// The two elements that a lane holds of an 8 by 8 matrix.
template <typename T>
static thread vec<T, 2> &held(thread simdgroup_matrix<T, 8, 8> &matrix) {
    return reinterpret_cast<thread vec<T, 2> &>(matrix.thread_elements());
}

template <typename T>
static simdgroup_matrix<T, 8, 8> matrix_of(vec<T, 2> values) {
    simdgroup_matrix<T, 8, 8> matrix;
    held(matrix) = values;
    return matrix;
}
