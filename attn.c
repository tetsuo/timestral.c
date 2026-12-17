/* Query tiling bounds scratch to O(seq). */
#include "internal.h"
#include "nn.h"
#include <math.h>
#include <stddef.h>
#ifdef TS_BLAS
#    ifdef __APPLE__
#        include <Accelerate/Accelerate.h>
#    else
#        include <cblas.h>
#    endif
#endif

static int covariate_key_allowed(const ts_attention_layout *layout, int group, int query, int key) {
    if (query == key) {
        return 1;
    }

    if (!layout->time_axis) {
        if (query >= layout->targets && key < layout->targets) {
            return 0;
        }
        return query < layout->targets + layout->past || key >= layout->targets + layout->past;
    }

    int enc = layout->encoder_patches, context = layout->context_patches;
    if (query < enc) {
        int known = group % layout->variates >= layout->targets + layout->past;
        return key < enc && (known || key <= query);
    }

    if (query - enc < context) {
        return 0;
    }
    return key < context || (key >= enc + context && key <= query);
}

void ts_attention(float *out,
                  const float *q,
                  const float *k,
                  const float *v,
                  const uint8_t *key_valid,
                  int groups,
                  int seq,
                  int heads,
                  int dim,
                  int causal,
                  const ts_attention_layout *layout,
                  float *scores) {
    int width = heads * dim;
    float scale = 1.0f / sqrtf((float)dim);

    for (int g = 0; g < groups; g++) {
        for (int h = 0; h < heads; h++) {
            const float *qg = q + (size_t)g * seq * width + h * dim;
            const float *kg = k + (size_t)g * seq * width + h * dim;
            const float *vg = v + (size_t)g * seq * width + h * dim;
            float *og = out + (size_t)g * seq * width + h * dim;

            for (int i = 0; i < seq;) {
                int nr = seq - i < 32 ? seq - i : 32;
                int nk = causal ? i + nr : seq;

                if (layout && layout->time_axis && i < layout->encoder_patches) {
                    if (nr > layout->encoder_patches - i) {
                        nr = layout->encoder_patches - i;
                    }
                    nk = layout->encoder_patches;
                }

#ifdef TS_BLAS
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nr, nk, dim, scale,
                            qg + (size_t)i * width, width, kg, width, 0.0f, scores, nk);
#else
                for (int r = 0; r < nr; r++) {
                    for (int j = 0; j < nk; j++) {
                        scores[(size_t)r * nk + j] =
                            nn_dot_f32(qg + (size_t)(i + r) * width, kg + (size_t)j * width, dim) *
                            scale;
                    }
                }
#endif

                for (int r = 0; r < nr; r++) {
                    for (int j = 0; j < nk; j++) {
                        int self = j == i + r;
                        if ((causal && j > i + r) || (!self && !key_valid[(size_t)g * seq + j]) ||
                            (layout && !covariate_key_allowed(layout, g, i + r, j))) {
                            scores[(size_t)r * nk + j] = -INFINITY;
                        }
                    }
                }

                nn_softmax(scores, nr, nk);

#ifdef TS_BLAS
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nr, dim, nk, 1.0f, scores, nk,
                            vg, width, 0.0f, og + (size_t)i * width, width);
#else
                for (int r = 0; r < nr; r++) {
                    float *o = og + (size_t)(i + r) * width;
                    for (int d = 0; d < dim; d++) {
                        o[d] = 0;
                    }
                    for (int j = 0; j < nk; j++) {
                        nn_axpy_inplace(o, vg + (size_t)j * width, scores[(size_t)r * nk + j], dim);
                    }
                }
#endif

                i += nr;
            }
        }
    }
}
