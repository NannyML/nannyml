"""Endpoint plots for rolling performance metrics."""

from typing import Optional

import plotly.graph_objects as go

from nannyml.plots.colors import Colors
from nannyml.smoothing import moving_average


def plot_rolling(result, metric: str, smoothing_window: Optional[int] = None) -> go.Figure:
    """Plot one performance metric for the analysis period at its window endpoints.

    Use the original per-window sampling errors and confidence bounds when
    available. The optional trailing mean is descriptive and has no band.
    """
    frame = result.filter(period='analysis').to_df()
    chunks = frame['chunk']
    values = frame[metric]
    dated = chunks['end_date'].notna().all()
    x = chunks['end_date'] if dated else chunks['end_index']
    figure = go.Figure()
    if 'lower_confidence_boundary' in values and 'upper_confidence_boundary' in values:
        figure.add_scatter(
            x=x, y=values['lower_confidence_boundary'], mode='lines', line_width=0, hoverinfo='skip', showlegend=False
        )
        figure.add_scatter(
            x=x,
            y=values['upper_confidence_boundary'],
            mode='lines',
            line_width=0,
            fill='tonexty',
            fillcolor=Colors.INDIGO_PERSIAN.transparent(0.12),
            hoverinfo='skip',
            name='Per-window confidence band',
        )
    hover = 'Window end: %{x}<br>Value: %{y:.4f}'
    if 'sampling_error' in values:
        hover += '<br>Sampling error: %{customdata:.4f}'
    figure.add_scatter(
        x=x,
        y=values['value'],
        customdata=values.get('sampling_error'),
        mode='lines+markers',
        name=metric,
        hovertemplate=hover + '<extra></extra>',
        line_color=Colors.INDIGO_PERSIAN.value,
    )
    if smoothing_window is not None:
        figure.add_scatter(
            x=x,
            y=moving_average(values['value'], smoothing_window),
            mode='lines',
            name=f'{smoothing_window}-window mean',
            line_color=Colors.GREEN_SEA.value,
        )
    figure.update_layout(
        xaxis_title='Window end' if dated else 'Last row index', yaxis_title=metric, template='plotly_white'
    )
    return figure
