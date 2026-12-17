# timestral

timestral is a C library for time series forecasts with [Timestral](https://huggingface.co/collections/mistralai/mistral-time-series) models.

## Build

Use a C11 compiler and CMake 3.23 or later. Run these commands from the project root:

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
```

## Model files

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli). Then download the model. For example:

```sh
hf download mistralai/Timestral-5M --local-dir models/Timestral-5M
```

## CLI

The included CLI forecasts a single series. Give the values from oldest to newest. The command writes the median, 10th percentile, and 90th percentile for each forecast step in JSON.

```sh
timestral --model models/Timestral-5M --values '10,12,11,13,12' --horizon 3
```

Use `timestral --help` to see the available options.

### Example: Predict daily sales

Suppose you have three weeks of daily sales and want to forecast the next three days.

```bash
timestral \
  --model models/Timestral-5M \
  --values '100,110,105,120,130,180,165,102,112,108,118,135,185,170,105,115,110,122,138,190,175' \
  --horizon 3
```

Actual output from running this locally, rounded:

```json
{
  "median": [112.31, 115.18, 111.86],
  "p10": [98.59, 99.98, 97.42],
  "p90": [128.70, 133.91, 129.18]
}
```

P10 and P90 represent the model's estimated central 80% prediction interval.

| Day      | Lower estimate | Median forecast | Upper estimate |
| :------- | -------------: | --------------: | -------------: |
| Tomorrow |          98.59 |          112.31 |         128.70 |
| Day 2    |          99.98 |          115.18 |         133.91 |
| Day 3    |          97.42 |          111.86 |         129.18 |

You can also pipe a CSV file directly:

```sh
tail -n 1000 sales.csv | \
  timestral --model ./5M --column sales --horizon 7
```

## C library

The C library supports batches, multivariate forecasts, and covariates. It returns 21 quantiles per forecast step.

This example forecasts one step and prints the median:

```c
#include <stdio.h>
#include <timestral.h>

int main(void) {
    char error[512];
    timestral_model *model = timestral_load("models/Timestral-5M", error, sizeof(error));
    if (!model) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }

    const float values[] = {10, 12, 11, 13, 12};
    size_t length = sizeof(values) / sizeof(values[0]);
    float forecast[TIMESTRAL_QUANTILES];
    int status = timestral_forecast(model, values, NULL, 1, 1, length, 1,
                                    NULL, forecast, error, sizeof(error));
    timestral_free(model);

    if (status != 0) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }

    printf("%g\n", forecast[TIMESTRAL_QUANTILES / 2]);
    return 0;
}
```

Save the code as `example.c` in the project root. After the release build and model download, compile and run the example from the project root:

```sh
cc -std=c11 -Iinclude example.c -Lbuild/release -Wl,-rpath,"$PWD/build/release" -ltimestral -o example
./example
```
