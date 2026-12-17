/* Link both archives into one process so the pool configured here is the one
 * Timestral would accidentally use if it called the pooled RMSNorm API. */
#include "timestral.h"
#include "nn.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

enum { CALLERS = 3, BATCH = 22, LENGTH = 2048, HORIZON = 24 };

/* Even the smallest supported model has width 192. */
_Static_assert(BATCH *(LENGTH / 32 + 1) * 192 > 262144, "must exceed pool threshold");

typedef struct {
    const timestral_model *model;
    float x[BATCH * LENGTH];
    float expected[BATCH * HORIZON * TIMESTRAL_QUANTILES];
} job;

static void run(const job *j, float *out) {
    char err[512];
    timestral_options opts = timestral_default_options();
    opts.symmetric_averaging = 0;

    int rc = timestral_forecast(j->model, j->x, NULL, BATCH, 1, LENGTH, HORIZON, &opts, out, err,
                                sizeof(err));
    if (rc) {
        fprintf(stderr, "%s\n", err);
    }
    assert(!rc);
}

static void *check(void *arg) {
    const job *j = arg;
    float out[BATCH * HORIZON * TIMESTRAL_QUANTILES];

    for (int i = 0; i < 2; i++) {
        run(j, out);
        assert(!memcmp(out, j->expected, sizeof(out)));
    }

    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    nn_set_threads(4);
    int workers = nn_num_threads(); /* OpenBLAS keeps libnn's auxiliary pool serial. */
#if defined(__APPLE__) || !defined(TS_BLAS)
    assert(workers == 4);
#endif

    char err[512];
    timestral_model *model = timestral_load(argv[1], err, sizeof(err));

    if (!model) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }

    static job jobs[CALLERS];
    pthread_t threads[CALLERS];

    for (int j = 0; j < CALLERS; j++) {
        jobs[j].model = model;
        for (int i = 0; i < BATCH * LENGTH; i++) {
            jobs[j].x[i] = i % 53 ? j + sinf(i / (12.f + j)) : NAN;
        }
        run(&jobs[j], jobs[j].expected);
    }

    for (int i = 0; i < CALLERS; i++) {
        assert(!pthread_create(&threads[i], NULL, check, &jobs[i]));
    }

    for (int i = 0; i < CALLERS; i++) {
        assert(!pthread_join(threads[i], NULL));
    }

    assert(nn_num_threads() == workers);
    printf("ok: %d simultaneous %s callers, libnn pool size %d, >=274560 RMSNorm elements\n", CALLERS,
           timestral_model_name(model), workers);

    timestral_free(model);
    nn_set_threads(1);

    return 0;
}
