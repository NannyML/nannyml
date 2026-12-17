"""Regression tests for rolling calculations and estimates."""

import numpy as np
import pandas as pd
import pytest

import nannyml as nml


@pytest.mark.parametrize('window, step', [(0, 1), (-1, 1), (2, 0), (1, 2), (True, 1), (2, 1.5)])
def test_invalid_window_or_step(window, step):
    with pytest.raises(nml.InvalidArgumentsException):
        nml.RollingChunker(window, step)


def test_window_budget_and_short_inputs():
    with pytest.raises(nml.InvalidArgumentsException):
        nml.RollingChunker(5, 1, max_windows=0)
    chunker = nml.RollingChunker(5, 1, max_windows=6)
    data = pd.DataFrame({'x': range(11)})
    with pytest.raises(nml.ChunkerException, match='7 windows'):
        chunker.split(data)
    with pytest.raises(nml.ChunkerException, match='window_size'):
        chunker.split(data.iloc[:4])
    assert len(chunker.split(data.iloc[:10])) == 6


def test_window_positions_are_local_and_only_complete_windows_are_returned():
    data = pd.DataFrame({'x': range(15)}, index=list('abcdefghijklmno'))
    chunks = nml.RollingChunker(window_size=4, step_size=2).split(data)
    assert len(chunks) == 6
    for i, chunk in enumerate(chunks):
        start = i * 2
        assert (chunk.start_index, chunk.end_index, chunk.chunk_index) == (start, start + 3, i)
        assert chunk.key == f'[{start}:{start+3}]'
        assert chunk.data.x.tolist() == list(range(start, start + 4))
        assert chunk.end_datetime is None
    chunks[0].data.iloc[2, 0] = -1
    assert chunks[1].data.iloc[0, 0] == data.iloc[2, 0] == 2


def test_timestamp_order_is_stable_and_boundaries_survive_column_selection():
    data = pd.DataFrame({'x': range(30), 'time': pd.to_datetime([2, 1, 3] * 10, unit='D')})
    chunker = nml.RollingChunker(5, 5, timestamp_column_name='time')
    chunks = chunker.split(data, columns=['x'])
    assert [c.data.x.tolist() for c in chunks] == [
        a.tolist() for a in np.split(data.sort_values('time', kind='stable').x.to_numpy(), 6)
    ]
    assert chunks[0].data.columns.tolist() == ['x']
    assert chunks[0].start_datetime == data.time.min()
    assert chunks[-1].end_datetime == data.time.max()
    with pytest.raises(nml.InvalidArgumentsException, match='time'):
        chunker.split(data[['x']])


def test_trailing_smoothing_keeps_index_and_raw_values():
    from nannyml.smoothing import exponential_moving_average, moving_average

    values = pd.Series([1.0, 3.0, 9.0, 7.0], index=[10, 20, 30, 40])
    pd.testing.assert_series_equal(moving_average(values, 2), pd.Series([np.nan, 2.0, 6.0, 8.0], index=values.index))
    pd.testing.assert_series_equal(
        exponential_moving_average(values, alpha=0.5), pd.Series([1.0, 2.0, 5.5, 6.25], index=values.index)
    )
    assert values.tolist() == [1, 3, 9, 7]


@pytest.fixture
def predictions():
    rng = np.random.default_rng(42)
    p = rng.uniform(0.02, 0.98, 2400)
    return pd.DataFrame(
        {
            'p': p,
            'label': rng.binomial(1, p),
            'prediction': (p >= 0.5).astype(int),
            'time': pd.date_range('2022-01-01', periods=len(p), freq='min'),
        }
    )


def test_rolling_accuracy_matches_pandas_without_crossing_reference_boundary(predictions):
    calculator = nml.PerformanceCalculator(
        y_true='label',
        y_pred='prediction',
        y_pred_proba='p',
        problem_type='classification_binary',
        metrics=['accuracy'],
        chunker=nml.RollingChunker(200, 100),
    )
    calculator.fit(predictions.iloc[:1200].copy())
    analysis = predictions.iloc[1200:].copy()
    result = calculator.calculate(analysis).filter(period='analysis').to_df()
    assert result['chunk', 'end_index'].tolist() == list(range(199, 1200, 100))
    expected = analysis.label.eq(analysis.prediction).rolling(200).mean().iloc[199::100]
    np.testing.assert_allclose(result['accuracy', 'value'], expected)


def test_rolling_cbpe_matches_estimates_on_separate_windows(predictions):
    config = dict(
        y_true='label',
        y_pred='prediction',
        y_pred_proba='p',
        problem_type='classification_binary',
        metrics=['accuracy', 'roc_auc'],
        timestamp_column_name='time',
    )
    reference = predictions.iloc[:1200]
    analysis = predictions.iloc[1200:].drop(columns='label')
    rolling = nml.CBPE(**config, chunker=nml.RollingChunker(200, 100, timestamp_column_name='time')).fit(
        reference.copy()
    )
    single = nml.CBPE(**config, chunk_size=200).fit(reference.copy())
    result = rolling.estimate(analysis.copy())
    actual = result.filter(period='analysis').to_df()
    expected = pd.concat(
        [
            single.estimate(analysis.iloc[i : i + 200].copy()).filter(period='analysis').to_df()
            for i in range(0, 1001, 100)
        ]
    )
    for key in ['value', 'sampling_error', 'lower_confidence_boundary', 'upper_confidence_boundary']:
        np.testing.assert_allclose(actual.xs(key, axis=1, level=1), expected.xs(key, axis=1, level=1))


def test_plot_uses_analysis_endpoints_and_original_bounds(predictions):
    from nannyml.plots.rolling import plot_rolling

    estimator = nml.CBPE(
        y_true='label',
        y_pred='prediction',
        y_pred_proba='p',
        problem_type='classification_binary',
        metrics=['accuracy'],
        chunker=nml.RollingChunker(200, 100),
    ).fit(predictions.iloc[:1200].copy())
    result = estimator.estimate(predictions.iloc[1200:].drop(columns='label'))
    frame = result.filter(period='analysis').to_df()
    figure = plot_rolling(result, 'accuracy', smoothing_window=3)
    lower, upper, raw, smoothed = figure.data
    np.testing.assert_allclose(raw.x, frame['chunk', 'end_index'])
    np.testing.assert_allclose(lower.y, frame['accuracy', 'lower_confidence_boundary'])
    np.testing.assert_allclose(upper.y, frame['accuracy', 'upper_confidence_boundary'])
    np.testing.assert_allclose(raw.y, frame['accuracy', 'value'])
    np.testing.assert_allclose(raw.customdata, frame['accuracy', 'sampling_error'])
    np.testing.assert_allclose(smoothed.y, frame['accuracy', 'value'].rolling(3).mean())


def test_parse_timestamp_strings_before_sorting_and_reject_missing_dates():
    data = pd.DataFrame({'date': ['1/10/2024', '1/2/2024'] * 6})
    chunks = nml.RollingChunker(2, 2, timestamp_column_name='date').split(data)
    assert chunks[0].start_datetime == pd.Timestamp('2024-01-02')
    assert chunks[-1].end_datetime == pd.Timestamp('2024-01-10')
    data.loc[0, 'date'] = None
    with pytest.raises(nml.InvalidArgumentsException, match='date'):
        nml.RollingChunker(2, 2, timestamp_column_name='date').split(data)


def test_simple_average_requires_positive_window():
    from nannyml.smoothing import moving_average

    with pytest.raises(ValueError):
        moving_average(pd.Series([1.0, 2.0]), 0)


def test_rolling_dle_matches_estimates_on_separate_windows(predictions):
    config = dict(
        feature_column_names=['p'],
        y_true='target',
        y_pred='predicted',
        metrics=['mae'],
        hyperparameters=dict(n_jobs=1, verbosity=-1, n_estimators=10, random_state=17),
    )
    predictions['predicted'] = 3 * predictions.p
    predictions['target'] = predictions.predicted + np.random.default_rng(42).normal(size=len(predictions))
    reference = predictions.iloc[:1200]
    analysis = predictions.iloc[1200:].drop(columns='target')
    estimator = nml.DLE(**config, chunker=nml.RollingChunker(200, 100)).fit(reference.copy())
    single = nml.DLE(**config, chunk_size=200).fit(reference.copy())
    actual = estimator.estimate(analysis.copy()).filter(period='analysis').to_df()
    expected = [
        single.estimate(analysis.iloc[i : i + 200].copy()).filter(period='analysis').to_df()['mae', 'value'].iloc[0]
        for i in range(0, 1001, 100)
    ]
    np.testing.assert_allclose(actual['mae', 'value'], expected)


def test_realized_performance_uses_dates_without_fabricating_a_band(predictions):
    from nannyml.plots.rolling import plot_rolling

    calculator = nml.PerformanceCalculator(
        y_true='label',
        y_pred='prediction',
        y_pred_proba='p',
        problem_type='classification_binary',
        metrics=['accuracy'],
        timestamp_column_name='time',
        chunker=nml.RollingChunker(200, 100, timestamp_column_name='time'),
    ).fit(predictions.iloc[:1200].copy())
    result = calculator.calculate(predictions.iloc[1200:].copy())
    figure = plot_rolling(result, 'accuracy')
    assert len(figure.data) == 1
    assert list(figure.data[0].x) == predictions.time.iloc[1399::100].tolist()
