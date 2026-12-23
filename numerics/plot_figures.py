"""Redraw all four vector figures using the archived numerical tables."""
from cross_prediction import make_figure
from four_state import plot as plot_four_state
from reproduce import build_plots, read_table


if __name__ == '__main__':
    plot_four_state(read_table('four_state'))
    build_plots(read_table('same_endpoint'), read_table('endpoint_collapse'),
                read_table('endpoint_theory'), read_table('thresholds'), read_table('saddle_layer'))
    make_figure(read_table('cross_prediction'), read_table('four_state_transfer'))
