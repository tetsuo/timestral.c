//! CPU forecasts with libtimestral. All input slices use row-major order.

mod ffi;
#[cfg(test)]
mod tests;

use std::ffi::{c_int, CStr, CString};
use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};

pub const QUANTILES: usize = 21;
pub const MAX_CONTEXT: usize = 32768;

/// Initialize with `Options::default()` before changing individual fields.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Options {
    /// Retain the latest 1 to 32768 observations.
    pub max_context: c_int,
    /// Decode 1 to 32 patches per block.
    pub block_patches: c_int,
    /// Set to 1 to average mirrored trajectories, or 0 to disable.
    pub symmetric_averaging: c_int,
    /// Set to 1 to clip nonnegative series at zero, or 0 to disable.
    pub clip_nonnegative: c_int,
    /// Nonnegative context-range multiplier. Zero disables clipping.
    pub quantile_cap: f32,
    /// Feedback medians at or above this magnitude become zero.
    pub extreme_value_threshold: f32,
}

impl Default for Options {
    fn default() -> Self {
        unsafe { ffi::timestral_default_options() }
    }
}

#[derive(Debug)]
pub enum Error {
    InvalidInput(&'static str),
    Native(String),
    OutOfMemory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => f.write_str(message),
            Self::Native(message) => f.write_str(message),
            Self::OutOfMemory => f.write_str("out of memory allocating Timestral buffers"),
        }
    }
}

impl std::error::Error for Error {}

fn native_error(buffer: &[u8]) -> Error {
    let message = CStr::from_bytes_until_nul(buffer).unwrap_or_default();
    Error::Native(message.to_string_lossy().into_owned())
}

fn with_capacity<T>(count: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::OutOfMemory)?;
    Ok(values)
}

fn optional_ptr<T>(slice: Option<&[T]>) -> *const T {
    slice.map_or(ptr::null(), <[T]>::as_ptr)
}

/// Quantile probabilities in output order. The median is at index 10.
pub fn quantile_levels() -> &'static [f64; QUANTILES] {
    // The C library owns an immutable array for the life of the process.
    unsafe { &*ffi::timestral_quantile_levels().cast() }
}

fn valid_size(n: usize) -> Option<usize> {
    (n != 0).then_some(n)
}

/// Number of output floats, or `None` for invalid dimensions or overflow.
pub fn output_size(batch: usize, variates: usize, horizon: usize) -> Option<usize> {
    valid_size(unsafe { ffi::timestral_output_size(batch, variates, horizon) })
}

/// Dimensions of the target histories and forecast horizon, in time steps.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub batch: usize,
    pub variates: usize,
    pub length: usize,
    pub horizon: usize,
}

/// Peak scratch bytes for a 5M model without covariates.
pub fn workspace_size(shape: Shape, options: &Options) -> Option<usize> {
    valid_size(unsafe {
        ffi::timestral_workspace_size(
            shape.batch,
            shape.variates,
            shape.length,
            shape.horizon,
            options,
        )
    })
}

/// Input tensors for [Model::forecast_with]. Empty covariate slices disable that input.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inputs<'a> {
    /// `[batch, variates, length]`, oldest first. Non-finite values are missing.
    pub context: &'a [f32],
    /// Same shape as the context. Zero marks a missing observation.
    pub mask: Option<&'a [u8]>,
    /// `[batch, past_count, length]`.
    pub past: &'a [f32],
    /// `[batch, known_count, length + horizon]`, history followed by future.
    pub known: &'a [f32],
}

impl Inputs<'_> {
    fn validate(&self, shape: Shape) -> Result<ffi::Covariates, Error> {
        let Shape {
            batch,
            variates,
            length,
            horizon,
        } = shape;
        let elements = batch
            .checked_mul(variates)
            .and_then(|n| n.checked_mul(length));
        if self.context.is_empty() || elements != Some(self.context.len()) {
            return Err(Error::InvalidInput("context length does not match shape"));
        }
        if self
            .mask
            .is_some_and(|mask| mask.len() != self.context.len())
        {
            return Err(Error::InvalidInput("mask length does not match context"));
        }
        let channels = |values: &[f32], steps: usize| {
            let width = batch
                .checked_mul(steps)
                .filter(|&width| values.len().is_multiple_of(width))
                .ok_or(Error::InvalidInput("covariate length does not match shape"))?;
            Ok(values.len() / width)
        };
        let total = length
            .checked_add(horizon)
            .ok_or(Error::InvalidInput("length overflow"))?;
        Ok(ffi::Covariates {
            past_count: channels(self.past, length)?,
            known_count: channels(self.known, total)?,
            past: self.past.as_ptr(),
            known: self.known.as_ptr(),
        })
    }
}

/// An immutable checkpoint. Concurrent calls use independent scratch buffers.
#[derive(Debug)]
pub struct Model(NonNull<ffi::Model>);

// The C API permits concurrent use. Only the owner can release the model.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::timestral_free(self.0.as_ptr()) }
    }
}

impl Model {
    /// Load config.json and model.safetensors. Keep both files unchanged until drop.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, Error> {
        let path = CString::new(directory.as_ref().as_os_str().as_encoded_bytes())
            .map_err(|_| Error::InvalidInput("model path contains a NUL byte"))?;
        let mut error = [0u8; 512];
        let raw =
            unsafe { ffi::timestral_load(path.as_ptr(), error.as_mut_ptr().cast(), error.len()) };
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| native_error(&error))
    }

    pub fn name(&self) -> &str {
        // A live model always has a non-null ASCII architecture label.
        unsafe { CStr::from_ptr(ffi::timestral_model_name(self.0.as_ptr())) }
            .to_str()
            .expect("invalid Timestral model label")
    }

    /// Peak scratch bytes for this architecture without covariates.
    pub fn workspace_size(&self, shape: Shape, options: &Options) -> Option<usize> {
        valid_size(unsafe {
            ffi::timestral_model_workspace_size(
                self.0.as_ptr(),
                shape.batch,
                shape.variates,
                shape.length,
                shape.horizon,
                options,
            )
        })
    }

    /// Peak scratch bytes including the specified covariate channels per batch item.
    pub fn covariate_workspace_size(
        &self,
        shape: Shape,
        past_count: usize,
        known_count: usize,
        options: &Options,
    ) -> Option<usize> {
        valid_size(unsafe {
            ffi::timestral_model_covariate_workspace_size(
                self.0.as_ptr(),
                shape.batch,
                shape.variates,
                shape.length,
                shape.horizon,
                past_count,
                known_count,
                options,
            )
        })
    }

    /// Forecast one series with default options. Each step contains all 21 quantiles.
    pub fn forecast(
        &self,
        context: &[f32],
        horizon: usize,
    ) -> Result<Vec<[f32; QUANTILES]>, Error> {
        let shape = Shape {
            batch: 1,
            variates: 1,
            length: context.len(),
            horizon,
        };
        let inputs = Inputs {
            context,
            ..Inputs::default()
        };
        self.forecast_with(shape, inputs, &Options::default())
    }

    /// Return target quantiles flattened in `[batch, variates, horizon]` order.
    pub fn forecast_with(
        &self,
        shape: Shape,
        inputs: Inputs<'_>,
        options: &Options,
    ) -> Result<Vec<[f32; QUANTILES]>, Error> {
        let cov = inputs.validate(shape)?;
        let Shape {
            batch,
            variates,
            length,
            horizon,
        } = shape;
        self.covariate_workspace_size(shape, cov.past_count, cov.known_count, options)
            .ok_or(Error::InvalidInput(
                "invalid forecast dimensions or options",
            ))?;
        let count = output_size(batch, variates, horizon)
            .ok_or(Error::InvalidInput("invalid output size"))?
            / QUANTILES;
        let mut out = with_capacity::<[f32; QUANTILES]>(count)?;
        let mut error = [0u8; 512];
        let model = self.0.as_ptr();
        let context = inputs.context.as_ptr();
        let mask = optional_ptr(inputs.mask);
        let dst = out.as_mut_ptr().cast();
        let err = error.as_mut_ptr().cast();
        // All slice lengths match the plan. C borrows the buffers only for this call.
        let status = unsafe {
            if cov.past_count == 0 && cov.known_count == 0 {
                ffi::timestral_forecast(
                    model,
                    context,
                    mask,
                    batch,
                    variates,
                    length,
                    horizon,
                    options,
                    dst,
                    err,
                    error.len(),
                )
            } else {
                ffi::timestral_forecast_covariates(
                    model,
                    context,
                    mask,
                    batch,
                    variates,
                    length,
                    horizon,
                    &cov,
                    options,
                    dst,
                    err,
                    error.len(),
                )
            }
        };
        match status {
            0 => {
                // Only success guarantees that C wrote every quantile.
                unsafe { out.set_len(count) };
                Ok(out)
            }
            ffi::NOMEM => Err(Error::OutOfMemory),
            _ => Err(native_error(&error)),
        }
    }
}

/// Scratch bytes for encoding one categorical row with a target history.
pub fn categorical_workspace_size(length: usize) -> Option<usize> {
    valid_size(unsafe { ffi::timestral_categorical_workspace_size(length) })
}

/// Encode history and optional future codes for a single covariate.
/// Supply a target history of `length` steps for smoothed means, or `None` for raw codes.
pub fn encode_categorical(
    codes: &[f64],
    length: usize,
    max_context: usize,
    target: Option<&[f32]>,
    mask: Option<&[u8]>,
) -> Result<Vec<f32>, Error> {
    if length == 0 || codes.len() < length || !(1..=MAX_CONTEXT).contains(&max_context) {
        return Err(Error::InvalidInput("invalid categorical dimensions"));
    }
    if target.is_some_and(|x| x.len() != length)
        || mask.is_some_and(|m| target.is_none() || m.len() != length)
    {
        return Err(Error::InvalidInput("invalid categorical target or mask"));
    }
    let bytes = if target.is_some() {
        categorical_workspace_size(length)
            .ok_or(Error::InvalidInput("categorical workspace overflow"))?
    } else {
        0
    };
    // u128 gives the scratch buffer malloc alignment on the supported 64-bit platforms.
    let mut scratch = with_capacity::<u128>(bytes.div_ceil(size_of::<u128>()))?;
    let mut out = with_capacity::<f32>(codes.len())?;
    let status = unsafe {
        ffi::timestral_encode_categorical(
            optional_ptr(target),
            optional_ptr(mask),
            length,
            max_context,
            codes.as_ptr(),
            codes.len() - length,
            out.as_mut_ptr(),
            scratch.as_mut_ptr().cast(),
            bytes,
        )
    };
    if status != 0 {
        return Err(Error::InvalidInput("invalid categorical codes"));
    }
    // The encoder writes one float per code on success.
    unsafe { out.set_len(codes.len()) };
    Ok(out)
}
