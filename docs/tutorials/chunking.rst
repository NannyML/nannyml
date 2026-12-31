.. _chunking:

======================================
Chunking
======================================

Why do we need chunks?
----------------------

NannyML monitors ML models in production by doing data drift detection and performance estimation or monitoring.
This functionality relies on aggregate metrics evaluated on samples of production data.
These samples are called :term:`chunks<Data Chunk>`.

All the results generated are
calculated and presented per chunk i.e., a chunk is a single data point on the monitoring results. You
can refer to the :ref:`Data Drift guide<data-drift>` or :ref:`Performance Estimation guide<performance-estimation>`
to review example results.



Walkthrough on creating chunks
------------------------------

To allow for flexibility, there are many ways to create chunks. The examples below will show how different
kinds of chunks can be created. The examples will be run based on the performance estimation flow on the
synthetic binary classification dataset provided by NannyML. First, we set up this dataset.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 1

Time-based chunking
~~~~~~~~~~~~~~~~~~~

Time-based chunking creates chunks based on time intervals. One chunk can contain all the observations
from a one hour, to a day, month or year. In most cases, such chunks will vary in the number of observations they
contain. Specify the ``chunk_period`` argument to get the appropriate split. The example below chunks data quarterly.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 2

.. nbtable::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cell: 3

.. note::
    Notice that each calendar quarter was considered, even if it was not fully covered with records.
    This means some chunks contain fewer observations (usually the last and the first). For example, see the first row above - Q3 is
    July-September, but the first record in the data is from the last day of August. The first chunk has ~1200
    observations, while the second and third contain above 3000.
    This can cause some chunks to be less reliably estimated or calculated.

Possible time offsets are listed in the table below:

+------------+------------+
| Alias      | Description|
+============+============+
| S          | second     |
+------------+------------+
| T, min     | minute     |
+------------+------------+
| H          | hour       |
+------------+------------+
| D          | day        |
+------------+------------+
| W          | week       |
+------------+------------+
| M          | month      |
+------------+------------+
| Q          | quarter    |
+------------+------------+
| A, y       | year       |
+------------+------------+


Size-based chunking
~~~~~~~~~~~~~~~~~~~

Chunks can be of fixed size, i.e., each chunk contains the same number of observations. Set this up by specifying the
``chunk_size`` parameter.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 4

.. nbtable::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cell: 5

.. note::
    If the number of observations is not divisible by the ``chunk_number`` required, by default,
    the leftover observations will form their own, incomplete chunk.
    Notice that on the last chunk the difference between the start_index and end_index is smaller than the chunk_size defined.

    Incomplete chunk behavior can be configured using the ``incomplete`` parameter.

    Check the :ref:`custom chunks <custom_chunk>` section if you want to change the default behaviour.

    .. nbimport::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cells: 6

    .. nbtable::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cell: 7

    .. nbimport::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cells: 8
        :show_output:


Number-based chunking
~~~~~~~~~~~~~~~~~~~~~

The total number of chunks can be set by the ``chunk_number`` parameter:

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 9
    :show_output:

.. note::
    Chunks created this way will be equal in size.

    If the number of observations is not divisible by the ``chunk_number`` required, by default,
    the leftover observations will form their own, incomplete chunk.
    Notice that on the last chunk the difference between the start_index and end_index is smaller than the chunk_size defined.

    Incomplete chunk behavior can be configured using the ``incomplete`` parameter.

    Check the :ref:`custom chunks <custom_chunk>` section if you want to change the default behavior.

    .. nbimport::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cells: 10

    .. nbtable::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cell: 11

    .. nbimport::
        :path: ./example_notebooks/Tutorial - Chunking.ipynb
        :cells: 12
        :show_output:

.. warning::
    The same splitting rule is always applied to the dataset used for fitting (**reference**) and the dataset of
    interest (in the presented case - **analysis**).

    Unless these two datasets are the same size, the chunk sizes
    can be considerably different. For example, if the **reference** dataset has 10 000 observations and the **analysis**
    dataset has 80 000, and chunking is number-based, chunks in **reference** will be much smaller than in
    the **analysis**.

    Additionally, if the data drift or performance estimation is calculated on
    combined **reference** and **analysis**, the results presented for **reference** will be calculated on different
    chunks than they were fitted.

Automatic chunking
~~~~~~~~~~~~~~~~~~

The default chunking method is count-based, with the desired count set to `10`.
This is used if a chunking method is not specified.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 13
    :show_output:


.. _custom_chunk:

Customize chunk behavior
------------------------

A custom :meth:`~nannyml.chunk.Chunker` instance can be provided to change the default way of handling incomplete chunks
or to handle a custom way of chunking the dataset.

For example, :meth:`~nannyml.chunk.SizeBasedChunker` can be used to ``drop`` the leftover observations to have fixed-sized chunks.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 14
    :show_output:

You could also chunk your data into a fixed number of chunks, choosing to append any leftover observations
to the last chunk.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 15
    :show_output:

You can then provide your custom chunker to the appropriate calculator or estimator.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 16

Rolling windows
---------------

Suppose you need 1,000 predictions for a useful estimate, but want to update it every 100 predictions.
Pass :class:`~nannyml.chunk.RollingChunker` to the calculator or estimator through its ``chunker`` argument.
The existing size-based and period-based chunkers continue to produce non-overlapping chunks.

Windows by number of observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import nannyml as nml
    from nannyml.plots.rolling import plot_rolling
    from nannyml.smoothing import exponential_moving_average

    reference, analysis, targets = nml.load_synthetic_car_loan_dataset()
    windows = nml.RollingChunker(
        window_size=1000, step_size=100, timestamp_column_name='timestamp', max_windows=500
    )
    config = dict(
        metrics=['accuracy'], y_true='repaid', y_pred='y_pred', y_pred_proba='y_pred_proba',
        problem_type='classification_binary', timestamp_column_name='timestamp', chunker=windows,
    )
    estimator = nml.CBPE(**config).fit(reference.copy())
    estimates = estimator.estimate(analysis.copy())
    figure = plot_rolling(estimates, 'accuracy', smoothing_window=3)
    values = estimates.filter(period='analysis').to_df()['accuracy', 'value']
    smoothed = exponential_moving_average(values, alpha=0.5)

    # Check the same windows when labels arrive.
    calculator = nml.PerformanceCalculator(**config).fit(reference.copy())
    realized = calculator.calculate(analysis.merge(targets, on='id', validate='one_to_one'))

Rows 0–999 form the first window, rows 100–1,099 the next. A timestamp column is optional here.
It determines the order of the rows. The number of observations in each window stays fixed even
when the time between predictions varies.

For N rows, width W and step S, a split produces 1 + floor((N - W) / S) windows. Setting S equal to W
gives disjoint windows.

Windows by elapsed time
~~~~~~~~~~~~~~~~~~~~~~~

To monitor the latest hour of transactions every minute, specify two fixed durations and a timestamp
column. The number of transactions per window now varies with traffic.

.. code-block:: python

    import pandas as pd
    import nannyml as nml

    windows = nml.RollingChunker(
        window_size='1h', step_size='1min', timestamp_column_name='timestamp', max_windows=200
    )
    transactions = pd.DataFrame({
        'timestamp': pd.to_datetime([
            '2026-01-01 09:00', '2026-01-01 09:01', '2026-01-01 09:01',
            '2026-01-01 09:30', '2026-01-01 10:00', '2026-01-01 10:02',
        ])
    })
    chunks = windows.split(transactions)
    assert [len(chunk) for chunk in chunks] == [4, 4, 2]

The first window starts at 09:00 and includes transactions up to, but excluding, 10:00.
The transaction at 10:00 enters the next window, which spans 09:01 to 10:01. The last timestamp
confirms that the window ending at 10:02 is complete. Empty windows are skipped without changing
the update schedule. The plot uses the scheduled end even if no transaction occurred at that time.

You can pass fixed pandas frequency strings or ``timedelta`` values. A day is 24 hours.
Calendar months have variable length and cannot be used. Mixing a row count with a duration is invalid.

Using either window type
~~~~~~~~~~~~~~~~~~~~~~~~

The step must be positive and no larger than the window. Supply the timestamp column name to both
the chunker and the calculator or estimator when using timestamps. Ties retain their input order.
The split restarts for each input, including reference and analysis. Each input must span at least
one full window. Incomplete trailing windows are omitted. No rows are retained between calls.

Smaller steps increase computation and memory use because each window holds its own copy of the
observations. Set ``max_windows`` to limit the number of scheduled windows per split before any copies
are made. This limit includes empty time windows.

The plot places each value at the end of its window. Hover to inspect the sampling error.
When the estimator provides confidence bounds, the band refers to each raw estimate individually.
Adjacent windows share observations, so consecutive alerts can reflect the same event. This also
affects thresholds learned from the reference windows. Check their behaviour on representative data.

Use ``nannyml.smoothing.moving_average(values, window=3)`` or the exponential average above to
summarize the trend within one period. These averages operate on metric values, not the underlying
observations. They leave the original estimates, bounds and alerts unchanged.

Chunks on plots with results
----------------------------

Finally, once the chunking method is selected, the full performance estimation can be run.

Each point on the plot represents a single chunk, with the y-axis showing the performance.
They are aligned on the x-axis with the date at the end of the chunk, not the date in the middle.
Plots are interactive - hovering over the point will display precise information about the period
to help prevent any confusion.

.. nbimport::
    :path: ./example_notebooks/Tutorial - Chunking.ipynb
    :cells: 17

.. image:: /_static/tutorials/chunking/chunk-size.svg
