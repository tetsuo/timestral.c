use super::Options;
use std::ffi::{c_char, c_int, c_void};

pub const NOMEM: c_int = -2;

#[repr(C)]
pub struct Model {
    _private: [u8; 0],
}

#[repr(C)]
pub struct Covariates {
    pub past_count: usize,
    pub known_count: usize,
    pub past: *const f32,
    pub known: *const f32,
}

unsafe extern "C" {
    pub fn timestral_default_options() -> Options;
    pub fn timestral_load(
        directory: *const c_char,
        error: *mut c_char,
        error_size: usize,
    ) -> *mut Model;
    pub fn timestral_free(model: *mut Model);
    pub fn timestral_model_name(model: *const Model) -> *const c_char;
    pub fn timestral_quantile_levels() -> *const f64;
    pub fn timestral_output_size(batch: usize, variates: usize, horizon: usize) -> usize;
    pub fn timestral_workspace_size(
        batch: usize,
        variates: usize,
        length: usize,
        horizon: usize,
        options: *const Options,
    ) -> usize;
    pub fn timestral_model_workspace_size(
        model: *const Model,
        batch: usize,
        variates: usize,
        length: usize,
        horizon: usize,
        options: *const Options,
    ) -> usize;
    pub fn timestral_model_covariate_workspace_size(
        model: *const Model,
        batch: usize,
        variates: usize,
        length: usize,
        horizon: usize,
        past_count: usize,
        known_count: usize,
        options: *const Options,
    ) -> usize;
    pub fn timestral_categorical_workspace_size(length: usize) -> usize;
    pub fn timestral_encode_categorical(
        target: *const f32,
        mask: *const u8,
        length: usize,
        max_context: usize,
        codes: *const f64,
        horizon: usize,
        out: *mut f32,
        workspace: *mut c_void,
        workspace_size: usize,
    ) -> c_int;
    pub fn timestral_forecast(
        model: *const Model,
        context: *const f32,
        mask: *const u8,
        batch: usize,
        variates: usize,
        length: usize,
        horizon: usize,
        options: *const Options,
        out: *mut f32,
        error: *mut c_char,
        error_size: usize,
    ) -> c_int;
    pub fn timestral_forecast_covariates(
        model: *const Model,
        context: *const f32,
        mask: *const u8,
        batch: usize,
        variates: usize,
        length: usize,
        horizon: usize,
        covariates: *const Covariates,
        options: *const Options,
        out: *mut f32,
        error: *mut c_char,
        error_size: usize,
    ) -> c_int;
}
