#include "timestral.h"
#include <float.h>
#include <math.h>

typedef struct {
    double code, sum;
    size_t count;
} category;

size_t timestral_categorical_workspace_size(size_t length) {
    return length && length <= SIZE_MAX / sizeof(category) ? length * sizeof(category) : 0;
}

static void sift_down(category *table, size_t count, size_t root) {
    while (root < count / 2) {
        size_t child = 2 * root + 1;
        if (child + 1 < count && table[child].code < table[child + 1].code) {
            child++;
        }
        if (table[root].code >= table[child].code) {
            break;
        }

        double code = table[root].code;
        table[root].code = table[child].code;
        table[child].code = code;
        root = child;
    }
}

static void sort_codes(category *table, size_t count) {
    for (size_t root = count / 2; root > 0;) {
        sift_down(table, count, --root);
    }

    for (size_t end = count; end > 1;) {
        double code = table[0].code;
        table[0].code = table[--end].code;
        table[end].code = code;
        sift_down(table, end, 0);
    }
}

static category *lookup(category *table, size_t count, double code, category *missing) {
    if (isnan(code)) {
        return missing;
    }

    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (table[mid].code < code) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    return lo < count && table[lo].code == code ? &table[lo] : NULL;
}

int timestral_encode_categorical(const float *target,
                                 const uint8_t *mask,
                                 size_t length,
                                 size_t max_context,
                                 const double *codes,
                                 size_t horizon,
                                 float *out,
                                 void *workspace,
                                 size_t workspace_size) {
    size_t required = timestral_categorical_workspace_size(length);
    if (!required || !codes || !out || !max_context || max_context > TIMESTRAL_MAX_CONTEXT ||
        horizon > SIZE_MAX / sizeof(double) - length ||
        (target &&
         (!workspace || workspace_size < required || (uintptr_t)workspace % _Alignof(category)))) {
        return TIMESTRAL_ERROR;
    }

    for (size_t t = 0; t < length + horizon; t++) {
        if (isinf(codes[t])) {
            return TIMESTRAL_ERROR;
        }
    }

    if (!target) {
        for (size_t t = 0; t < length + horizon; t++) {
            out[t] = codes[t] > FLT_MAX ? FLT_MAX : codes[t] < -FLT_MAX ? -FLT_MAX : (float)codes[t];
        }
        return 0;
    }

    category *table = workspace, missing = {0};
    size_t count = 0;

    for (size_t t = 0; t < length; t++) {
        if (isfinite(codes[t])) {
            table[count++].code = codes[t];
        }
    }

    sort_codes(table, count);
    size_t unique = 0;
    for (size_t i = 0; i < count; i++) {
        if (!unique || table[i].code != table[unique - 1].code) {
            table[unique++].code = table[i].code;
        }
    }

    for (size_t i = 0; i < unique; i++) {
        table[i].sum = 0;
        table[i].count = 0;
    }

    size_t start = length > max_context ? length - max_context : 0, observed = 0;
    double total = 0;
    float last = NAN;

    for (size_t t = 0; t < length; t++) {
        if (isfinite(target[t]) && (!mask || mask[t])) {
            last = target[t];
        }
        if (t >= start && isfinite(last)) {
            category *slot = lookup(table, unique, codes[t], &missing);
            slot->sum += last;
            slot->count++;
            total += last;
            observed++;
        }
    }

    double mean = observed ? total / (double)observed : 0;
    last = NAN;

    for (size_t t = 0; t < length + horizon; t++) {
        if (t < length && isfinite(target[t]) && (!mask || mask[t])) {
            last = target[t];
        }
        category *slot = lookup(table, unique, codes[t], &missing);
        double encoded = slot ? (mean + slot->sum) / (1.0 + (double)slot->count) : mean;
        /* A missing code outside the retained, started target is padding. */
        out[t] =
            t < length && (t < start || !isfinite(last)) && isnan(codes[t]) ? NAN : (float)encoded;
    }
    return 0;
}
