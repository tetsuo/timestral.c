use super::*;

#[test]
fn native_defaults_and_sizes() {
    let options = Options::default();
    assert_eq!(options.max_context as usize, MAX_CONTEXT);
    assert_eq!(options.block_patches, 32);
    assert_eq!(options.symmetric_averaging, 1);
    assert_eq!(options.clip_nonnegative, 1);
    assert_eq!(options.quantile_cap, 1e4);
    assert_eq!(options.extreme_value_threshold, 1e30);

    let levels = quantile_levels();
    assert_eq!([levels[2], levels[10], levels[18]], [0.1, 0.5, 0.9]);
    assert!(levels.windows(2).all(|p| p[0] < p[1]));

    assert_eq!(output_size(2, 1, 33), Some(2 * 33 * QUANTILES));
    assert_eq!(output_size(usize::MAX, 2, 1), None);
    assert_eq!(output_size(1, 1, 0), None);

    let shape = Shape {
        batch: 2,
        variates: 1,
        length: 65,
        horizon: 33,
    };

    let bytes = workspace_size(shape, &options).unwrap();
    let single = Options {
        symmetric_averaging: 0,
        ..options
    };
    assert_eq!(
        bytes - workspace_size(shape, &single).unwrap(),
        2 * 33 * QUANTILES * size_of::<f32>()
    );

    let invalid = Options {
        extreme_value_threshold: f32::NAN,
        ..options
    };
    assert_eq!(workspace_size(shape, &invalid), None);
}

#[test]
fn loader_reports_native_and_path_errors() {
    let err = Model::load("missing-checkpoint").unwrap_err();
    assert!(matches!(err, Error::Native(ref msg) if msg.contains("config.json")));

    assert!(matches!(
        Model::load("bad\0path"),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn input_lengths_and_overflow() {
    let shape = Shape {
        batch: 2,
        variates: 2,
        length: 3,
        horizon: 1,
    };

    let inputs = Inputs {
        context: &[1.; 12],
        mask: Some(&[1; 12]),
        past: &[2.; 6],
        known: &[3.; 16],
    };

    let cov = inputs.validate(shape).unwrap();
    assert_eq!((cov.past_count, cov.known_count), (1, 2));

    for bad in [
        Inputs {
            context: &[1.; 11],
            ..inputs
        },
        Inputs {
            mask: Some(&[1; 11]),
            ..inputs
        },
        Inputs {
            past: &[1.; 5],
            ..inputs
        },
        Inputs {
            known: &[1.; 7],
            ..inputs
        },
    ] {
        assert!(bad.validate(shape).is_err());
    }

    for bad in [
        Shape { batch: 0, ..shape },
        Shape {
            variates: usize::MAX,
            ..shape
        },
        Shape {
            horizon: usize::MAX,
            ..shape
        },
        Shape {
            horizon: usize::MAX / 2,
            ..shape
        },
    ] {
        assert!(inputs.validate(bad).is_err());
    }
}

#[test]
fn categorical_means_missing_codes_and_raw_values() {
    let codes = [f64::NAN, 1., 1., 2., 3., 1.];
    let target = [f32::NAN, 2., 100., 8.];
    let mask = [1, 1, 0, 1];

    let values = encode_categorical(&codes, 4, 4, Some(&target), Some(&mask)).unwrap();
    assert!(values[0].is_nan());
    assert_eq!(&values[1..], &[8. / 3., 8. / 3., 6., 4., 8. / 3.]);

    let raw = encode_categorical(&[f64::MAX, -f64::MAX, f64::NAN], 2, 2, None, None).unwrap();
    assert_eq!(&raw[..2], &[f32::MAX, f32::MIN]);
    assert!(raw[2].is_nan());
}

#[test]
fn categorical_invalid_buffers_and_codes() {
    assert_eq!(categorical_workspace_size(0), None);
    assert_eq!(categorical_workspace_size(usize::MAX), None);

    assert!(encode_categorical(&[1.], 2, 2, None, None).is_err());
    assert!(encode_categorical(&[1.], 1, 1, Some(&[]), None).is_err());
    assert!(encode_categorical(&[1.], 1, 1, Some(&[1.]), Some(&[])).is_err());

    assert!(encode_categorical(&[f64::INFINITY], 1, 1, None, None).is_err());
}

#[test]
#[ignore = "set TIMESTRAL_MODEL to a checkpoint directory"]
fn shared_model_forecasts() {
    let model = Model::load(std::env::var_os("TIMESTRAL_MODEL").unwrap()).unwrap();
    assert!(model.name().starts_with("Timestral-"));

    let options = Options::default();
    let shape = Shape {
        batch: 2,
        variates: 2,
        length: 3,
        horizon: 2,
    };

    let plain = model.workspace_size(shape, &options).unwrap();
    assert_eq!(
        model.covariate_workspace_size(shape, 0, 0, &options),
        Some(plain)
    );
    assert!(
        model
            .covariate_workspace_size(shape, 1, 1, &options)
            .unwrap()
            > plain
    );

    let inputs = Inputs {
        context: &[1., 2., 3., 8., 4., 2., 1., 2., 3., 8., 4., 2.],
        mask: Some(&[1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1]),
        past: &[0., 1., 0., 0., 1., 0.],
        known: &[1., 2., 3., 4., 5., 1., 2., 3., 4., 5.],
    };

    std::thread::scope(|scope| {
        let single = scope.spawn(|| model.forecast(&[1., f32::NAN, 3.], 2).unwrap());
        let batch = model.forecast_with(shape, inputs, &options).unwrap();

        assert_eq!(batch.len(), 8);
        assert_eq!(batch[..4], batch[4..]);

        let single = single.join().unwrap();
        assert_eq!(single.len(), 2);

        for step in single.iter().chain(&batch) {
            assert!(step.iter().all(|q| q.is_finite()));
            assert!(step.windows(2).all(|q| q[0] <= q[1]));
        }
    });

    assert!(model.forecast(&[], 1).is_err());
    assert!(model.forecast(&[1.], 0).is_err());
    assert!(model.forecast(&[1.], i32::MAX as usize).is_err());
}
