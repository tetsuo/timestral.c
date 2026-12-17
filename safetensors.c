/* Uses bounded yyjson parsing and validates shapes, offsets, and overlap before
 * exposing mmap pointers. */
#include "safetensors.h"
#include <yyjson.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void ts_safetensors_close(ts_safetensors *sf) {
    if (!sf) {
        return;
    }
    if (sf->mapping) {
        munmap(sf->mapping, sf->file_size);
    }
    free(sf);
}

const ts_tensor *ts_safetensors_find(const ts_safetensors *sf, const char *name) {
    for (int i = 0; i < sf->count; i++) {
        if (!strcmp(sf->tensors[i].name, name)) {
            return &sf->tensors[i];
        }
    }
    return NULL;
}

const void *ts_safetensors_data(const ts_safetensors *sf, const ts_tensor *t) {
    return (const char *)sf->mapping + sf->data_start + t->offset;
}

ts_safetensors *ts_safetensors_open(const char *path, char *err, size_t errlen) {
    ts_safetensors *sf = NULL;
    yyjson_doc *doc = NULL;
    int fd = open(path, O_RDONLY);
    const char *why = "cannot open weights";
    if (fd < 0) {
        goto fail;
    }

    struct stat st;
    if (fstat(fd, &st) || st.st_size < 8 || (uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        why = "invalid weights file size";
        goto fail;
    }

    sf = calloc(1, sizeof(*sf));
    if (!sf) {
        close(fd);
        why = "out of memory";
        goto fail;
    }

    sf->file_size = (size_t)st.st_size;
    sf->mapping = mmap(NULL, sf->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (sf->mapping == MAP_FAILED) {
        sf->mapping = NULL;
        why = "cannot map weights";
        goto fail;
    }

    const unsigned char *p = sf->mapping;
    uint64_t header = 0;
    for (int i = 0; i < 8; i++) {
        header |= (uint64_t)p[i] << (8 * i);
    }

    why = "invalid safetensors header";
    if (header > sf->file_size - 8 || header > 16 * 1024 * 1024) {
        goto fail;
    }
    sf->data_start = 8 + (size_t)header;
    if (sf->data_start % _Alignof(float)) {
        goto fail;
    }

    doc = yyjson_read((const char *)p + 8, (size_t)header, 0);
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        goto fail;
    }

    size_t idx, max;
    yyjson_val *key, *val;
    yyjson_obj_foreach(root, idx, max, key, val) {
        const char *name = yyjson_get_str(key);
        if (!strcmp(name, "__metadata__")) {
            if (!yyjson_is_obj(val)) {
                goto fail;
            }
            continue;
        }
        if (!yyjson_is_obj(val) || sf->count == TS_MAX_TENSORS ||
            yyjson_get_len(key) >= sizeof(sf->tensors[0].name) ||
            strlen(name) != yyjson_get_len(key) || ts_safetensors_find(sf, name)) {
            goto fail;
        }

        ts_tensor *t = &sf->tensors[sf->count];
        memcpy(t->name, name, strlen(name) + 1);
        yyjson_val *dtype = yyjson_obj_get(val, "dtype");
        if (!yyjson_equals_str(dtype, "F32")) {
            why = "weights must be F32";
            goto fail;
        }
        memcpy(t->dtype, "F32", 4);

        yyjson_val *shape = yyjson_obj_get(val, "shape");
        if (!yyjson_is_arr(shape) || yyjson_arr_size(shape) > 8) {
            goto fail;
        }
        t->ndim = (int)yyjson_arr_size(shape);
        size_t elements = 1;
        for (int d = 0; d < t->ndim; d++) {
            yyjson_val *v = yyjson_arr_get(shape, (size_t)d);
            if (!yyjson_is_uint(v) || yyjson_get_uint(v) > INT64_MAX) {
                goto fail;
            }
            uint64_t n = yyjson_get_uint(v);
            if (n && elements > SIZE_MAX / n) {
                goto fail;
            }
            elements *= (size_t)n;
            t->shape[d] = (int64_t)n;
        }

        yyjson_val *offsets = yyjson_obj_get(val, "data_offsets");
        if (!yyjson_is_arr(offsets) || yyjson_arr_size(offsets) != 2) {
            goto fail;
        }
        yyjson_val *lo = yyjson_arr_get(offsets, 0), *hi = yyjson_arr_get(offsets, 1);
        if (!yyjson_is_uint(lo) || !yyjson_is_uint(hi)) {
            goto fail;
        }
        uint64_t a = yyjson_get_uint(lo), b = yyjson_get_uint(hi);
        if (a > b || b > sf->file_size - sf->data_start || a % _Alignof(float) ||
            elements > SIZE_MAX / sizeof(float) || b - a != elements * sizeof(float)) {
            goto fail;
        }
        t->offset = (size_t)a;
        t->bytes = (size_t)(b - a);

        for (int j = 0; j < sf->count; j++) {
            const ts_tensor *u = &sf->tensors[j];
            if (t->bytes && u->bytes && t->offset < u->offset + u->bytes &&
                u->offset < t->offset + t->bytes) {
                goto fail;
            }
        }
        sf->count++;
    }

    if (!sf->count) {
        goto fail;
    }
    yyjson_doc_free(doc);
    if (err && errlen) {
        err[0] = 0;
    }
    return sf;

fail:
    if (err && errlen) {
        snprintf(err, errlen, "%s: %s", why, path);
    }
    yyjson_doc_free(doc);
    ts_safetensors_close(sf);
    return NULL;
}
