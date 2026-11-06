import numpy as np
import pytest

from unseen_awg.probability_models import (
    ConstantSigma,
    NormalProbabilityModel,
    NotLargerThanFixedDate,
    build_probability_model,
    gumbel_max_sample,
)


def test_gumbel_max_sample_output_shape():
    rng = np.random.default_rng()
    unnormalized_logp = np.array([0.0, 1.0, 2.0])
    assert gumbel_max_sample(unnormalized_logp, rng, 1).shape == (1,)
    assert gumbel_max_sample(unnormalized_logp, rng, (2, 3)).shape == (2, 3)
    unnormalized_logp = np.array([0.0])
    assert gumbel_max_sample(unnormalized_logp, rng, 1).shape == (1,)
    unnormalized_logp = np.array(0.0)
    assert gumbel_max_sample(unnormalized_logp, rng, 1).shape == (1,)
    unnormalized_logp = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    assert gumbel_max_sample(unnormalized_logp, rng, 1).shape == (1,)


def test_gumbel_max_sample_output_type():
    rng = np.random.default_rng()
    unnormalized_logp = np.array([0.0, 1.0, 2.0])
    assert isinstance(gumbel_max_sample(unnormalized_logp, rng, 1), np.ndarray)
    assert gumbel_max_sample(unnormalized_logp, rng, 1).dtype == np.int64


def test_gumbel_max_sample_output_range():
    rng = np.random.default_rng()
    unnormalized_logp = np.array([0.0, 1.0, 2.0])
    result = gumbel_max_sample(unnormalized_logp, rng, 1000)
    assert np.all(result >= 0)
    assert np.all(result < len(unnormalized_logp))


def test_gumbel_max_sample_deterministic():
    rng = np.random.default_rng(0)
    unnormalized_logp = np.array([-np.inf, 2.0])
    result = gumbel_max_sample(unnormalized_logp, rng, 1000)
    assert np.array_equal(result, np.full(shape=(1000,), fill_value=1, dtype=np.int_))


def test_build_probability_model_without_constraints():
    model = build_probability_model({"sigma": "constant"}, sigma=2.5)
    assert isinstance(model, NormalProbabilityModel)
    assert isinstance(model.sigma_model, ConstantSigma)
    assert model.sigma_model.sigma == 2.5
    assert model.constraints == ()


@pytest.mark.parametrize("dates", [{}, {"date_max": np.datetime64("2015-12-31", "ns")}])
def test_build_probability_model_requires_dates_of_forecast_window(dates):
    spec = {
        "sigma": "constant",
        "constraints": [{"kind": "exclude_forecast_window", "extra_days": 5}],
    }
    with pytest.raises(ValueError, match="requires date_"):
        build_probability_model(spec, sigma=2.5, **dates)


def test_build_probability_model_with_date_max():
    date_max = np.datetime64("2015-12-31", "ns")
    model = build_probability_model(
        {"sigma": "constant", "constraints": ["not_larger_than_fixed_date"]},
        sigma=2.5,
        date_max=date_max,
    )
    (constraint,) = model.constraints
    assert isinstance(constraint, NotLargerThanFixedDate)
    assert constraint.date_max == date_max
