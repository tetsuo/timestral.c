#define _POSIX_C_SOURCE 200809L

#include "timestral.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(FILE *stream, const char *name) {
    const char *slash = strrchr(name, '/');
    fprintf(stream, "Usage: %s --model DIR [--values V | [--csv F] [--column C]] [--horizon N]\n",
            slash ? slash + 1 : name);
}

static int integer(const char *text, int *result) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || !*text || *end || value < 1 || value > INT_MAX - 32) {
        return 0;
    }
    *result = (int)value;
    return 1;
}

static float *parse_values(const char *text, size_t *length) {
    size_t capacity = 1;
    for (const char *p = text; *p; p++) {
        if (*p == ',') {
            capacity++;
        }
    }

    if (capacity > SIZE_MAX / sizeof(float)) {
        return NULL;
    }
    float *values = malloc(capacity * sizeof(float));
    if (!values) {
        return NULL;
    }

    const char *p = text;
    *length = 0;
    for (;;) {
        char *end;
        errno = 0;
        float value = strtof(p, &end);
        if (end == p || errno || isinf(value)) {
            break;
        }
        while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') {
            end++;
        }
        if (*end && *end != ',') {
            break;
        }
        values[(*length)++] = value;
        if (!*end) {
            return values;
        }
        p = end + 1;
    }

    free(values);
    return NULL;
}

/* Split a single CSV record in place. Quoted fields may contain commas and doubled quotes. */
static char *csv_field(char **next) {
    char *p = *next + strspn(*next, " \t");
    char *start = p, *end;

    if (*p == '"') {
        start = end = ++p;
        for (;;) {
            if (!*p) {
                return NULL;
            }
            if (*p == '"') {
                p++;
                if (*p != '"') {
                    break;
                }
            }
            *end++ = *p++;
        }
        p += strspn(p, " \t");
    } else {
        p += strcspn(p, ",\"");
        end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) {
            end--;
        }
    }

    if (*p && *p != ',') {
        return NULL;
    }
    *next = *p ? p + 1 : NULL;
    *end = '\0';
    return start;
}

static float *read_csv(FILE *stream, const char *name, size_t *length) {
    size_t column = 0, width = 0, line = 0, capacity = 0, count = 0;
    char *row = NULL;

    if (name && strspn(name, "0123456789") == strlen(name)) {
        int index;
        if (!integer(name, &index)) {
            fprintf(stderr, "expected a column name or positive column number\n");
            return NULL;
        }
        column = (size_t)index;
        name = NULL;
    }

    const size_t keep = TIMESTRAL_MAX_CONTEXT;
    float *values = malloc(2 * keep * sizeof(*values));
    if (!values) {
        fprintf(stderr, "cannot allocate CSV input buffer\n");
        return NULL;
    }

    ssize_t n;
    while ((n = getline(&row, &capacity, stream)) >= 0) {
        line++;
        if (memchr(row, '\0', (size_t)n)) {
            fprintf(stderr, "CSV line %zu: unexpected NUL byte\n", line);
            goto fail;
        }
        while (n && (row[n - 1] == '\n' || row[n - 1] == '\r')) {
            row[--n] = '\0';
        }

        char *next = row;
        if (line == 1 && !strncmp(next, "\xef\xbb\xbf", 3)) {
            next += 3;
        }
        if (!next[strspn(next, " \t")]) {
            continue;
        }

        int first = !width;
        size_t fields = 0;
        char *cell = NULL;

        while (next) {
            char *field = csv_field(&next);
            if (!field) {
                fprintf(stderr, "CSV line %zu: invalid quoting\n", line);
                goto fail;
            }
            fields++;
            if (first && name && !strcmp(field, name)) {
                if (column) {
                    fprintf(stderr, "CSV line %zu: duplicate column '%s'\n", line, name);
                    goto fail;
                }
                column = fields;
            }
            if (!column || column == fields) {
                cell = field;
            }
        }

        if (first) {
            width = fields;
            if (name) {
                if (column) {
                    continue;
                }
                fprintf(stderr, "CSV line %zu: no column named '%s'\n", line, name);
                goto fail;
            }
            if (!column) {
                column = width;
            }
            if (column > width) {
                fprintf(stderr, "CSV line %zu: no column %zu\n", line, column);
                goto fail;
            }
        } else if (fields != width) {
            fprintf(stderr, "CSV line %zu: expected %zu fields, got %zu\n", line, width, fields);
            goto fail;
        }

        float value = NAN;
        cell += strspn(cell, " \t");
        if (*cell) {
            char *end;
            errno = 0;
            value = strtof(cell, &end);
            if (first && end == cell && (isalpha((unsigned char)*cell) || *cell == '_')) {
                continue;
            }
            if (end == cell || errno || isinf(value) || end[strspn(end, " \t")] != '\0') {
                fprintf(stderr, "CSV line %zu: invalid observation in column %zu\n", line, column);
                goto fail;
            }
        }

        /* The forecaster only uses the most recent context. Compact in blocks, not per row. */
        if (count == 2 * keep) {
            memcpy(values, values + keep, keep * sizeof(*values));
            count = keep;
        }
        values[count++] = value;
    }

    if (ferror(stream) || !feof(stream)) {
        fprintf(stderr, "CSV read error after line %zu\n", line);
        goto fail;
    }
    if (!count) {
        fprintf(stderr, "no CSV observations\n");
        goto fail;
    }
    free(row);
    *length = count;
    return values;

fail:
    free(row);
    free(values);
    return NULL;
}

static void print_quantile(const char *name, const float *out, int horizon, int q, int comma) {
    printf("  \"%s\": [", name);
    for (int t = 0; t < horizon; t++) {
        printf("%s%.9g", t ? ", " : "", out[(size_t)t * 21 + q]);
    }
    printf("]%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    const char *model_dir = NULL, *text = NULL, *csv = NULL, *column = NULL;
    int horizon = 24;

    for (int i = 1; i < argc; i++) {
        const char *flag = argv[i];
        if (!strcmp(flag, "--help")) {
            usage(stdout, argv[0]);
            return 0;
        }
        if (strcmp(flag, "--model") && strcmp(flag, "--values") && strcmp(flag, "--horizon") &&
            strcmp(flag, "--csv") && strcmp(flag, "--column")) {
            fprintf(stderr, "unknown option: %s\n", flag);
            usage(stderr, argv[0]);
            return 2;
        }
        if (++i == argc) {
            fprintf(stderr, "missing value for %s\n", flag);
            usage(stderr, argv[0]);
            return 2;
        }

        const char *value = argv[i];
        if (!strcmp(flag, "--model")) {
            model_dir = value;
        } else if (!strcmp(flag, "--values")) {
            text = value;
        } else if (!strcmp(flag, "--csv")) {
            csv = value;
        } else if (!strcmp(flag, "--column")) {
            column = value;
        } else if (!integer(value, &horizon)) {
            fprintf(stderr, "invalid horizon: %s\n", value);
            return 2;
        }
    }

    if (text && (csv || column)) {
        fprintf(stderr, "--values cannot be combined with --csv or --column\n");
        return 2;
    }
    if (!model_dir || !*model_dir || (!text && !csv && isatty(STDIN_FILENO))) {
        usage(stderr, argv[0]);
        return 2;
    }

    size_t length = 0;
    float *input;
    if (text) {
        input = parse_values(text, &length);
        if (!input) {
            fprintf(stderr, "invalid observations or allocation failure\n");
        }
    } else {
        FILE *stream = !csv || !strcmp(csv, "-") ? stdin : fopen(csv, "r");
        if (!stream) {
            perror(csv);
            return 2;
        }
        input = read_csv(stream, column, &length);
        if (stream != stdin) {
            fclose(stream);
        }
    }
    if (!input) {
        return 2;
    }

    char error[512];
    timestral_model *model = timestral_load(model_dir, error, sizeof(error));
    if (!model) {
        fprintf(stderr, "%s\n", error);
        free(input);
        return 1;
    }

    size_t count = timestral_output_size(1, 1, (size_t)horizon);
    float *out = count ? malloc(count * sizeof(float)) : NULL;
    int result = 1;
    if (!out) {
        fprintf(stderr, "output allocation failed\n");
    } else if (timestral_forecast(model, input, NULL, 1, 1, length, (size_t)horizon, NULL, out, error,
                                  sizeof(error))) {
        fprintf(stderr, "%s\n", error);
    } else {
        puts("{");
        print_quantile("median", out, horizon, 10, 1);
        print_quantile("p10", out, horizon, 2, 1);
        print_quantile("p90", out, horizon, 18, 0);
        puts("}");
        result = 0;
    }

    free(out);
    free(input);
    timestral_free(model);
    return result;
}
