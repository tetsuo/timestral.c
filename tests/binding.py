"""ctypes helpers for tests and benchmarks."""
import ctypes as C
from pathlib import Path

import numpy as np


class Options(C.Structure):
    _fields_ = [("max_context", C.c_int),
                ("block_patches", C.c_int),
                ("symmetric_averaging", C.c_int),
                ("clip_nonnegative", C.c_int),
                ("quantile_cap", C.c_float),
                ("extreme_value_threshold", C.c_float)]


class Covariates(C.Structure):
    _fields_ = [("past_count", C.c_size_t),
                ("known_count", C.c_size_t),
                ("past", C.c_void_p),
                ("known", C.c_void_p)]


class Native:
    def __init__(self, library, model):
        self.lib = C.CDLL(str(Path(library).resolve()))

        self.lib.timestral_default_options.restype = Options
        self.lib.timestral_load.argtypes = [C.c_char_p, C.c_void_p, C.c_size_t]
        self.lib.timestral_load.restype = C.c_void_p
        self.lib.timestral_free.argtypes = [C.c_void_p]

        self.lib.timestral_categorical_workspace_size.argtypes = [C.c_size_t]
        self.lib.timestral_categorical_workspace_size.restype = C.c_size_t
        self.lib.timestral_encode_categorical.argtypes = [C.c_void_p, C.c_void_p,
            C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t]

        self.lib.timestral_forecast.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t,
            C.c_size_t, C.c_size_t, C.POINTER(Options), C.c_void_p,
            C.c_void_p, C.c_size_t]
        self.lib.timestral_forecast_covariates.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t,
            C.c_size_t, C.c_size_t, C.POINTER(Covariates), C.POINTER(Options),
            C.c_void_p, C.c_void_p, C.c_size_t]

        error = C.create_string_buffer(512)
        self.handle = self.lib.timestral_load(str(Path(model).resolve()).encode(), error, len(error))
        if not self.handle:
            raise ValueError(error.value.decode())

    def close(self):
        if self.handle:
            self.lib.timestral_free(self.handle)
            self.handle = None

    def forecast(self, values, horizon, mask=None, past_covariates=None, known_covariates=None,
                 categorical_past_covariates=None, categorical_known_covariates=None, **kwargs):
        x = np.ascontiguousarray(values, dtype=np.float32)

        if x.ndim == 1:
            x = x[None, None]
        elif x.ndim == 2:
            x = x[:, None]
        if x.ndim != 3:
            raise ValueError("expected (B,V,T), (B,T), or (T,)")

        observed = None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8).reshape(x.shape)

        opts = self.lib.timestral_default_options()
        for key, value in kwargs.items():
            if key not in dict(Options._fields_):
                raise ValueError(key)
            setattr(opts, key, value)

        out = np.empty((*x.shape[:2], horizon, 21), dtype=np.float32)
        error = C.create_string_buffer(512)

        def covariate_array(values, length, dtype=np.float32):
            if values is None:
                return None

            array = np.ascontiguousarray(values, dtype=dtype)
            if array.ndim == 2:
                array = array[:, None]
            if array.ndim != 3 or array.shape[0] != x.shape[0] or array.shape[2] != length:
                raise ValueError("covariate dimensions do not match the context and horizon")
            return array

        past = covariate_array(past_covariates, x.shape[-1])
        known = covariate_array(known_covariates, x.shape[-1] + horizon)

        for name, codes in (("past", categorical_past_covariates), ("known", categorical_known_covariates)):
            length = x.shape[-1] + (horizon if name == "known" else 0)
            categories = covariate_array(codes, length, np.float64)

            if categories is None:
                continue

            encoded = np.empty(categories.shape, dtype=np.float32)
            capacity = self.lib.timestral_categorical_workspace_size(x.shape[-1])
            workspace = C.create_string_buffer(capacity)

            for b in range(x.shape[0]):
                for c in range(categories.shape[1]):
                    target = x[b, 0].ctypes.data if x.shape[1] == 1 else None
                    mask_ptr = observed[b, 0].ctypes.data if observed is not None and x.shape[1] == 1 else None

                    if self.lib.timestral_encode_categorical(target, mask_ptr, x.shape[-1], opts.max_context,
                        categories[b, c].ctypes.data, length - x.shape[-1], encoded[b, c].ctypes.data,
                        workspace, capacity):
                        raise ValueError("invalid categorical input")

            if name == "past":
                past = encoded if past is None else np.concatenate((past, encoded), axis=1)
            else:
                known = encoded if known is None else np.concatenate((known, encoded), axis=1)

        cov = Covariates(0 if past is None else past.shape[1], 0 if known is None else known.shape[1],
                         None if past is None else past.ctypes.data, None if known is None else known.ctypes.data)

        status = self.lib.timestral_forecast_covariates(self.handle, x.ctypes.data,
            None if observed is None else observed.ctypes.data, *x.shape, horizon, C.byref(cov),
            C.byref(opts), out.ctypes.data, error, len(error))

        if status:
            raise ValueError(error.value.decode())
        return out
