# timestral

**libtimestral** is a C library for time series forecasts with [Timestral](https://huggingface.co/collections/mistralai/mistral-time-series) models.

## Model files

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

Then download the model. For example:

```sh
hf download mistralai/Timestral-5M --local-dir models/Timestral-5M
```

## Command line

The included CLI example forecasts a single series.

```sh
timestral \
  --model models/Timestral-5M \
  --values '10,12,11,13,12' \
  --horizon 3
```

Give the values from oldest to newest. The command writes the median, 10th percentile, and 90th percentile for each forecast step in JSON.

Use `timestral --help` to see the available options.

## C library

Include `<timestral.h>`. Load the model with `timestral_load()` and make a forecast with `timestral_forecast()`. The library returns 21 quantiles for each forecast step. When you no longer need the model, call `timestral_free()`.
