#ifndef TS_SAFETENSORS_H
#define TS_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#define TS_MAX_TENSORS 1024

typedef struct {
    char name[256];
    int ndim;
    int64_t shape[8];
    char dtype[8];
    size_t offset, bytes;
} ts_tensor;

typedef struct {
    void *mapping;
    size_t file_size, data_start;
    int count;
    ts_tensor tensors[TS_MAX_TENSORS];
} ts_safetensors;

ts_safetensors *ts_safetensors_open(const char *path, char *err, size_t errlen);
void ts_safetensors_close(ts_safetensors *sf);
const ts_tensor *ts_safetensors_find(const ts_safetensors *sf, const char *name);
const void *ts_safetensors_data(const ts_safetensors *sf, const ts_tensor *t);

#endif
