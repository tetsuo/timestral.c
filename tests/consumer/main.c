#include <timestral.h>
#include <math.h>
#include <stdio.h>

int main(int argc, char **argv) {
    timestral_options options = timestral_default_options();
    if (timestral_output_size(1, 1, 2) != 2 * TIMESTRAL_QUANTILES ||
        !timestral_workspace_size(1, 1, 4, 2, &options) || !timestral_categorical_workspace_size(4) ||
        timestral_quantile_levels()[10] != 0.5) {
        return 1;
    }

    char error[512] = {0};
    const char *path = argc == 2 ? argv[1] : "missing-checkpoint";
    timestral_model *model = timestral_load(path, error, sizeof(error));
    if (argc == 1) {
        /* Also exercise the loader when no weights are available in CI. */
        if (!model) {
            return !error[0];
        }
        timestral_free(model);
        return 1;
    }
    if (!model) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }

    float input[] = {1, 2, 3, 4};
    float out[2 * TIMESTRAL_QUANTILES];
    int rc = timestral_forecast(model, input, NULL, 1, 1, 4, 2, &options, out, error, sizeof(error));
    timestral_free(model);
    if (rc) {
        fprintf(stderr, "%s\n", error);
    }
    return rc || !isfinite(out[10]);
}
