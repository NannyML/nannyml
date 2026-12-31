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


def test_time_windows_use_elapsed_time_and_keep_ties_together():
    origin = pd.Timestamp('2026-01-01 09:00', tz='UTC')
    times = origin + pd.to_timedelta([61, 0, 1, 60, 1, 62.5, 3, 60], unit='min')
    data = pd.DataFrame({'time': times, 'x': range(8)})
    chunker = nml.RollingChunker('1h', '1min', timestamp_column_name='time', max_windows=3)
    chunks = chunker.split(data, columns=['x'])
    assert [c.data.x.tolist() for c in chunks] == [[1, 2, 4, 6], [2, 4, 6, 3, 7], [6, 3, 7, 0]]
    assert [(c.start_index, c.end_index) for c in chunks] == [(0, 3), (1, 5), (3, 6)]
    assert [c.start_datetime for c in chunks] == list(pd.date_range(origin, periods=3, freq='min'))
    assert [c.end_datetime for c in chunks] == list(pd.date_range(origin + pd.Timedelta('1h'), periods=3, freq='min'))
    assert all(c.data.columns.tolist() == ['x'] for c in chunks)
    chunks[0].data.iloc[1, 0] = -1
    assert chunks[1].data.x.iloc[0] == data.x.iloc[2] == 2


def test_disjoint_time_windows_skip_gaps_without_moving_the_grid():
    times = pd.to_datetime(['2026-01-01 09:00', '2026-01-01 12:15', '2026-01-01 13:15'])
    data = pd.DataFrame({'time': times})
    hour = pd.Timedelta(hours=1)
    chunks = nml.RollingChunker(hour, hour, timestamp_column_name='time').split(data)
    assert [c.start_datetime.hour for c in chunks] == [9, 12]
    assert [c.end_datetime.hour for c in chunks] == [10, 13]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert [len(c) for c in chunks] == [1, 1]
    with pytest.raises(nml.ChunkerException, match='max_windows'):
        nml.RollingChunker('1h', '1min', timestamp_column_name='time', max_windows=10).split(data)


def test_time_window_requires_a_full_duration_and_a_timestamp():
    with pytest.raises(nml.InvalidArgumentsException, match='timestamp_column_name'):
        nml.RollingChunker('1h', '1min')
    chunker = nml.RollingChunker('1h', '1min', timestamp_column_name='time')
    data = pd.DataFrame({'time': pd.date_range('2026-01-01', periods=60, freq='min')})
    for frame in [data, data.iloc[:0]]:
        with pytest.raises(nml.ChunkerException, match='window_size'):
            chunker.split(frame)
    data.loc[0, 'time'] = pd.NaT
    with pytest.raises(nml.InvalidArgumentsException, match='time'):
        chunker.split(data)


@pytest.mark.parametrize(
    'window, step',
    [
        (100, '10min'),
        ('1h', 1),
        ('1h', '0min'),
        ('1h', '-1min'),
        ('1h', '2h'),
        ('1h', 'NaT'),
        ('1h', '10'),
        ('bad', '1h'),
        ('1M', '1D'),
    ],
)
def test_invalid_time_windows(window, step):
    with pytest.raises(nml.InvalidArgumentsException):
        nml.RollingChunker(window, step, timestamp_column_name='time')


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


def test_time_windows_match_independent_accuracy_calculations_and_estimates(predictions):
    from nannyml.plots.rolling import plot_rolling

    reference = predictions.iloc[:1200].copy()
    analysis = predictions.iloc[1200:].copy()
    analysis = analysis.drop(index=[1202, 1207, 1218, 1310, 1395])
    config = dict(
        y_true='label',
        y_pred='prediction',
        y_pred_proba='p',
        problem_type='classification_binary',
        metrics=['accuracy'],
        timestamp_column_name='time',
    )
    windows = nml.RollingChunker('2h', '30min', timestamp_column_name='time')
    calculator = nml.PerformanceCalculator(**config, chunker=windows).fit(reference.copy())
    estimator = nml.CBPE(**config, chunker=windows).fit(reference.copy())
    independent = nml.CBPE(**config, chunk_size=120).fit(reference.copy())
    realized = calculator.calculate(analysis.copy()).filter(period='analysis').to_df()
    result = estimator.estimate(analysis.drop(columns='label'))
    estimates = result.filter(period='analysis').to_df()
    ends = pd.date_range('2022-01-01 22:00', '2022-01-02 15:30', freq='30min')
    assert list(realized['chunk', 'end_date']) == list(ends)
    assert list(plot_rolling(result, 'accuracy').data[-1].x) == list(ends)
    for i, end in enumerate(ends):
        subset = analysis[(analysis.time >= end - pd.Timedelta('2h')) & (analysis.time < end)]
        assert realized['accuracy', 'value'].iloc[i] == pytest.approx(subset.prediction.eq(subset.label).mean())
        expected = independent.estimate(subset.drop(columns='label')).filter(period='analysis').to_df()
        for key in ['value', 'sampling_error', 'lower_confidence_boundary', 'upper_confidence_boundary']:
            assert estimates['accuracy', key].iloc[i] == pytest.approx(expected['accuracy', key].iloc[0])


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
