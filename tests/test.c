#include "timestral.h"
#include "nn.h"
#include "safetensors.h"
#include "internal.h"
#include <assert.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void near(float a, float b) { assert(fabsf(a - b) < 2e-5f); }

static void categorical(void) {
    float target[] = {NAN, 2, NAN, 6, NAN, 10}, out[10];
    double codes[] = {NAN,      16777216, 16777217, NAN,      16777216,
                      16777217, 16777218, NAN,      16777216, 16777217};
    size_t bytes = timestral_categorical_workspace_size(6);
    void *workspace = malloc(bytes);
    assert(workspace && bytes);

    assert(!timestral_encode_categorical(target, NULL, 6, 6, codes, 4, out, workspace, bytes));
    assert(isnan(out[0]));
    near(out[1], 4.4f);
    near(out[2], 17.2f / 3);
    near(out[3], 5.6f);
    near(out[6], 5.2f);
    near(out[7], 5.6f);
    near(out[8], 4.4f);
    near(out[9], 17.2f / 3);

    assert(!timestral_encode_categorical(target, NULL, 6, 3, codes, 4, out, workspace, bytes));
    assert(isnan(out[0]));
    near(out[1], 20.0f / 3);
    near(out[2], 26.0f / 3);
    near(out[6], 22.0f / 3);

    uint8_t mask[] = {0, 1, 0, 1, 0, 0};
    assert(!timestral_encode_categorical(target, mask, 6, 3, codes, 4, out, workspace, bytes));
    for (int i = 1; i < 10; i++) {
        near(out[i], 6);
    }

    memset(mask, 0, sizeof(mask));
    assert(!timestral_encode_categorical(target, mask, 6, 6, codes, 4, out, workspace, bytes));
    assert(isnan(out[0]) && isnan(out[3]));
    near(out[1], 0);
    near(out[7], 0);

    assert(timestral_encode_categorical(target, NULL, 6, 6, codes, 4, out, workspace, bytes - 1));
    assert(timestral_encode_categorical(target, NULL, 6, 6, codes, 4, out, NULL, bytes));
    assert(timestral_encode_categorical(target, NULL, 6, 0, codes, 4, out, workspace, bytes));
    assert(timestral_encode_categorical(target, NULL, 6, 6, codes, SIZE_MAX, out, workspace, bytes));
    codes[9] = INFINITY;
    assert(timestral_encode_categorical(target, NULL, 6, 6, codes, 4, out, workspace, bytes));

    double raw[] = {NAN, -1e300, 1e300, 42};
    assert(!timestral_encode_categorical(NULL, NULL, 3, 3, raw, 1, out, NULL, 0));
    assert(isnan(out[0]) && out[1] == -FLT_MAX && out[2] == FLT_MAX && out[3] == 42);
    assert(!timestral_categorical_workspace_size(0));
    assert(!timestral_categorical_workspace_size(SIZE_MAX));
    free(workspace);

    size_t length = 32768;
    float *large_target = malloc(length * sizeof(float));
    double *large_codes = malloc((length + 1) * sizeof(double));
    float *large_out = malloc((length + 1) * sizeof(float));
    bytes = timestral_categorical_workspace_size(length);
    workspace = malloc(bytes);
    assert(large_target && large_codes && large_out && workspace);
    double mean = 0;
    for (size_t t = 0; t <= length; t++) {
        large_codes[t] = (double)t;
        if (t < length) {
            large_target[t] = (float)(t % 7);
            if (t >= length - 1024) {
                mean += large_target[t] / 1024.0;
            }
        }
    }

    assert(!timestral_encode_categorical(large_target, NULL, length, 1024, large_codes, 1, large_out,
                                         workspace, bytes));
    near(large_out[0], (float)mean);
    near(large_out[length - 1], (float)((mean + large_target[length - 1]) / 2));
    near(large_out[length], (float)mean);

    free(workspace);
    free(large_out);
    free(large_codes);
    free(large_target);
    puts("ok: categorical means, missing/unseen codes, retained history, masks and raw codes");
}

static void kernels(void) {
    float x[] = {1, 2, 3, 4}, weights[] = {1, 0, 0, 1}, out[4], bias[] = {.5f, -.5f};
    nn_linear(out, x, weights, bias, 2, 2, 2);
    near(out[0], 1.5f);
    near(out[1], 1.5f);
    near(out[2], 3.5f);
    near(out[3], 3.5f);

    float scale[] = {1, 1};
    nn_rms_norm_serial(out, x, scale, 2, 2, 1e-6f);
    near(out[0], 1 / sqrtf(2.5f + 1e-6f));

    int positions[] = {0, 7};
    float cos[16], sin[16], z[16], original[16];
    for (int i = 0; i < 16; i++) {
        original[i] = z[i] = (float)(i + 1);
    }
    nn_compute_rope_neox(cos, sin, positions, 2, 8, 4, 10000);
    nn_apply_rope_neox(z, cos, sin, 2, 1, 8);
    for (int i = 0; i < 8; i++) {
        near(z[i], original[i]);
    }
    near(z[10], original[10]);
    near(z[11], original[11]);
    near(z[14], original[14]);
    near(z[15], original[15]);

    /* Invalid keys stay closed except for their own query's diagonal. */
    float q[6] = {0}, k[6] = {0}, v[] = {1, 2, 3, 4, 5, 6}, attention[6], scratch[96];
    uint8_t valid[] = {0, 1, 1};
    ts_attention(attention, q, k, v, valid, 1, 3, 1, 2, 1, NULL, scratch);
    near(attention[0], 1);
    near(attention[2], 3);
    near(attention[4], 4);
    ts_attention(attention, q, k, v, valid, 1, 3, 1, 2, 0, NULL, scratch);
    near(attention[0], 3);
    near(attention[2], 4);
    near(attention[4], 4);

    ts_attention_layout layout = {0, 3, 2, 3, 1, 1};
    float cq[18] = {0}, ck[18] = {0}, cv[18], ca[18], cs[192];
    uint8_t observed[18];
    for (int i = 0; i < 18; i++) {
        cv[i] = (float)(i % 6 + 1);
        observed[i] = 1;
    }
    layout.time_axis = 1;
    ts_attention(ca, cq, ck, cv, observed, 3, 6, 1, 1, 0, &layout, cs);
    near(ca[0], 1);
    near(ca[1], 1.5f);
    near(ca[3], 4);
    near(ca[4], 5);
    near(ca[5], 3);
    near(ca[12], 2);
    near(ca[13], 2);
    near(ca[17], 3);

    layout.time_axis = 0;
    cv[0] = 1;
    cv[1] = 10;
    cv[2] = 100;
    ts_attention(ca, cq, ck, cv, observed, 1, 3, 1, 1, 0, &layout, cs);
    near(ca[0], 37);
    near(ca[1], 55);
    near(ca[2], 100);

    observed[2] = 0;
    ts_attention(ca, cq, ck, cv, observed, 1, 3, 1, 1, 0, &layout, cs);
    near(ca[0], 5.5f);
    near(ca[1], 10);
    near(ca[2], 100);
    puts("ok: linear, RMSNorm, partial RoPE, masked attention");
}

static void malformed(void) {
    const char *directory = getenv("TMPDIR");
    if (!directory || !*directory) {
        directory = "/tmp";
    }

    const char suffix[] = "/timestral-test-XXXXXX";
    size_t capacity = strlen(directory) + sizeof(suffix);
    char *path = malloc(capacity), err[256];
    assert(path);
    snprintf(path, capacity, "%s%s", directory, suffix);
    int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    assert(f);

    const char *json = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,400]}}";
    size_t n = strlen(json), padded = (n + 7) / 8 * 8;
    unsigned char header[8];
    for (int i = 0; i < 8; i++) {
        header[i] = (unsigned char)((uint64_t)padded >> (i * 8));
    }
    assert(fwrite(header, 1, 8, f) == 8);
    assert(fwrite(json, 1, n, f) == n);
    for (size_t i = n; i < padded; i++) {
        fputc(' ', f);
    }
    fclose(f);

    assert(!ts_safetensors_open(path, err, sizeof(err)));
    assert(*err);
    assert(!unlink(path));
    assert(!timestral_load(path, err, sizeof(err)));
    assert(*err);
    free(path);

    assert(timestral_output_size(1, 2, 3) == 126);
    assert(!timestral_output_size(SIZE_MAX, 2, 1));
    assert(!timestral_output_size(1, 1, SIZE_MAX));
    assert(!timestral_output_size(0, 1, 1));

    timestral_options opts = timestral_default_options();
    size_t mirrored = timestral_workspace_size(2, 1, 65, 33, &opts);
    assert(mirrored > 0);
    opts.symmetric_averaging = 0;
    size_t single = timestral_workspace_size(2, 1, 65, 33, &opts);
    assert(mirrored == single + timestral_output_size(2, 1, 33) * sizeof(float));
    assert(!timestral_workspace_size(SIZE_MAX, 1, 65, 33, &opts));
    assert(!timestral_workspace_size(1, 1, 0, 33, &opts));
    opts.block_patches = 0;
    assert(!timestral_workspace_size(1, 1, 65, 33, &opts));
    opts = timestral_default_options();
    assert(opts.extreme_value_threshold == 1e30f);
    opts.extreme_value_threshold = 0;
    assert(timestral_workspace_size(2, 1, 65, 33, &opts) == mirrored);

    const float invalid_thresholds[] = {-1, INFINITY, -INFINITY, NAN};
    for (size_t i = 0; i < sizeof(invalid_thresholds) / sizeof(*invalid_thresholds); i++) {
        opts.extreme_value_threshold = invalid_thresholds[i];
        assert(!timestral_workspace_size(1, 1, 65, 33, &opts));
    }
    puts("ok: malformed weights, missing model, size overflow");
}

static void config_errors(void) {
    const char *directory = getenv("TMPDIR");
    if (!directory || !*directory) {
        directory = "/tmp";
    }

    const char suffix[] = "/timestral-config-XXXXXX";
    size_t capacity = strlen(directory) + sizeof(suffix);
    char *dir = malloc(capacity), *path = malloc(capacity + sizeof("/config.json"));
    char err[512];
    assert(dir && path);
    snprintf(dir, capacity, "%s%s", directory, suffix);
    assert(mkdtemp(dir));
    snprintf(path, capacity + sizeof("/config.json"), "%s/config.json", dir);

    assert(!timestral_load(dir, err, sizeof(err)));
    assert(strstr(err, path) && strstr(err, strerror(ENOENT)));
    assert(!timestral_load(dir, NULL, 0));
    assert(!timestral_load(dir, NULL, sizeof(err)));
    char small[] = {'x', 'y', 'z'};
    assert(!timestral_load(dir, small, 0));
    assert(small[0] == 'x');
    assert(!timestral_load(dir, small, 1));
    assert(small[0] == '\0' && small[1] == 'y' && small[2] == 'z');

    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fputs("{\"patch_size\":}", f) >= 0);
    assert(!fclose(f));
    assert(!timestral_load(dir, err, sizeof(err)));
    assert(strstr(err, path) && strstr(err, "unexpected character") && strstr(err, "at byte 14"));

    f = fopen(path, "wb");
    assert(f);
    assert(fputs("{}", f) >= 0);
    assert(!fclose(f));
    assert(!timestral_load(dir, err, sizeof(err)));
    assert(strstr(err, path) && strstr(err, "unsupported Timestral configuration"));
    assert(!unlink(path));
    assert(!rmdir(dir));
    free(path);
    free(dir);

    char long_path[4096];
    memset(long_path, 'x', sizeof(long_path) - 1);
    long_path[sizeof(long_path) - 1] = '\0';
    assert(!timestral_load(long_path, err, sizeof(err)));
    assert(strstr(err, "path is too long"));
    puts(
        "ok: configuration file errors, JSON errors, unsupported configuration, error buffer bounds");
}

static void forecast(const char *dir) {
    char err[512];
    timestral_model *model = timestral_load(dir, err, sizeof(err));
    if (!model) {
        fprintf(stderr, "%s\n", err);
        abort();
    }

    float x[2 * 65], out[2 * 33 * 21];
    uint8_t mask[2 * 65];
    for (int i = 0; i < 130; i++) {
        x[i] = sinf((float)i * .2f);
        mask[i] = i % 7 != 0;
    }

    timestral_options opts = timestral_default_options();
    opts.symmetric_averaging = 0;
    assert(!timestral_forecast(model, x, mask, 1, 2, 65, 33, &opts, out, err, sizeof(err)));
    for (int t = 0; t < 66; t++) {
        for (int k = 0; k < 21; k++) {
            assert(isfinite(out[t * 21 + k]));
            if (k) {
                assert(out[t * 21 + k] >= out[t * 21 + k - 1]);
            }
        }
    }

    opts.block_patches = 0;
    assert(timestral_forecast(model, x, NULL, 1, 2, 65, 33, &opts, out, err, sizeof(err)) == -1);
    assert(timestral_forecast(model, x, NULL, 0, 1, 65, 33, NULL, out, err, sizeof(err)) == -1);
    opts = timestral_default_options();
    opts.extreme_value_threshold = NAN;
    out[0] = -123;
    assert(timestral_forecast(model, x, NULL, 1, 2, 65, 33, &opts, out, err, sizeof(err)) ==
           TIMESTRAL_ERROR);
    assert(out[0] == -123);

    float feedback_input[65], normal[65 * 21], reset[65 * 21];
    for (int i = 0; i < 65; i++) {
        feedback_input[i] = 1 + i * .01f;
    }
    opts = timestral_default_options();
    opts.block_patches = 1;
    opts.max_context = 96;
    opts.symmetric_averaging = 0;
    assert(!timestral_forecast(model, feedback_input, NULL, 1, 1, 65, 65, &opts, normal, err,
                               sizeof(err)));
    opts.extreme_value_threshold = 0;
    assert(!timestral_forecast(model, feedback_input, NULL, 1, 1, 65, 65, &opts, reset, err,
                               sizeof(err)));
    assert(!memcmp(normal, reset, 32 * 21 * sizeof(float)));
    assert(memcmp(normal + 32 * 21, reset + 32 * 21, 33 * 21 * sizeof(float)));

    /* Cover context trimming, the 1024-step block boundary, and a final partial patch. */
    float *large = malloc(33001 * sizeof(float));
    float *long_out = malloc(1057 * 21 * sizeof(float));
    assert(large && long_out);
    for (int i = 0; i < 33001; i++) {
        large[i] = 10 + sinf(i * .01f);
    }
    opts = timestral_default_options();
    assert(!timestral_forecast(model, large, NULL, 1, 1, 33001, 1057, &opts, long_out, err,
                               sizeof(err)));
    for (int i = 0; i < 1057 * 21; i++) {
        assert(isfinite(long_out[i]));
    }
    opts.max_context = 1;
    opts.block_patches = 1;
    assert(!timestral_forecast(model, x, NULL, 1, 1, 65, 97, &opts, long_out, err, sizeof(err)));

    timestral_covariates cov = {1, 1, x, x};
    assert(!timestral_forecast_covariates(model, x, mask, 1, 2, 65, 65, &cov, &opts, long_out, err,
                                          sizeof(err)));
    for (int i = 0; i < 2 * 65 * 21; i++) {
        assert(isfinite(long_out[i]));
        if (i % 21) {
            assert(long_out[i] >= long_out[i - 1]);
        }
    }

    cov.known = large;
    opts = timestral_default_options();
    opts.max_context = 128;
    assert(!timestral_forecast_covariates(model, x, mask, 1, 1, 65, 1057, &cov, &opts, long_out, err,
                                          sizeof(err)));
    for (int i = 0; i < 1057 * 21; i++) {
        assert(isfinite(long_out[i]));
        if (i % 21) {
            assert(long_out[i] >= long_out[i - 1]);
        }
    }

    cov.known = NULL;
    assert(timestral_forecast_covariates(model, x, mask, 1, 2, 65, 65, &cov, &opts, long_out, err,
                                         sizeof(err)) == TIMESTRAL_ERROR);
    cov.known = x;
    cov.known_count = SIZE_MAX;
    assert(timestral_forecast_covariates(model, x, mask, 1, 2, 65, 65, &cov, &opts, long_out, err,
                                         sizeof(err)) == TIMESTRAL_ERROR);

    free(large);
    free(long_out);
    timestral_free(model);
    puts("ok: multivariate forecasts, masks, quantile order, rollout, trimming, bad options");
}

static void architectures(void) {
    timestral_options opts = timestral_default_options();
    size_t previous = 0;
    for (int i = 0; i < 4; i++) {
        timestral_model model = {.architecture = &ts_architectures[i]};
        size_t one = timestral_model_workspace_size(&model, 1, 1, 32768, 32, &opts);
        size_t two = timestral_model_workspace_size(&model, 2, 1, 32768, 32, &opts);
        assert(one > previous && two > one && one <= 64u * 1024 * 1024);
        if (!i) {
            assert(one == timestral_workspace_size(1, 1, 32768, 32, &opts));
        }
        assert(!strcmp(timestral_model_name(&model), ts_architectures[i].name));
        assert(!timestral_model_workspace_size(&model, SIZE_MAX, 1, 32768, 32, &opts));
        assert(timestral_model_covariate_workspace_size(&model, 1, 1, 32768, 32, 0, 0, &opts) == one);

        size_t covariates =
            timestral_model_covariate_workspace_size(&model, 1, 1, 32768, 32, 1, 1, &opts);
        assert(covariates > one);
        opts.symmetric_averaging = 0;
        size_t unmirrored =
            timestral_model_covariate_workspace_size(&model, 1, 1, 32768, 32, 1, 1, &opts);
        assert(covariates - unmirrored == timestral_output_size(1, 1, 32) * sizeof(float));
        opts.symmetric_averaging = 1;
        assert(!timestral_model_covariate_workspace_size(&model, 1, 1, SIZE_MAX, 32, 1, 1, &opts));
        assert(!timestral_model_covariate_workspace_size(&model, 1, 1, 65, 32, SIZE_MAX, 1, &opts));
        assert(!timestral_model_covariate_workspace_size(&model, 1, 1, 65, 32, 1, SIZE_MAX, &opts));
        printf("ok: %s full-context scratch %zu / %zu bytes for one / two rows\n",
               timestral_model_name(&model), one, two);
        previous = one;
    }

    assert(!timestral_model_workspace_size(NULL, 1, 1, 1, 1, &opts));
    assert(!timestral_model_name(NULL));
}

int main(int argc, char **argv) {
    categorical();
    kernels();
    malformed();
    config_errors();
    architectures();
    if (argc > 1) {
        forecast(argv[1]);
    }
    return 0;
}
