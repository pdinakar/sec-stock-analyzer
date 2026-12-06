
import numpy as np
from src.dcf_sensitivity import (
    calculate_ev,
    calculate_ev_sensitivity
)


def test_calculate_ev():

    fcff = [
        100e6,
        110e6,
        120e6,
        130e6,
        140e6
    ]

    ev = calculate_ev(
        fcff,
        wacc=0.08,
        terminal_growth=0.03
    )

    assert np.isfinite(ev)
    assert ev > 0


def test_invalid_wacc():

    fcff = [100e6, 110e6, 120e6]

    ev = calculate_ev(
        fcff,
        wacc=0.03,
        terminal_growth=0.04
    )

    assert np.isnan(ev)


def test_ev_sensitivity():

    fcff = [
        100e6,
        110e6,
        120e6,
        130e6,
        140e6
    ]

    ev_df, price_df = calculate_ev_sensitivity(
        fcff,
        wacc_range=[0.07, 0.08, 0.09],
        growth_range=[0.02, 0.03, 0.04],
        cash=200e6,
        debt=100e6,
        shares=10e6
    )

    assert ev_df.shape == (3, 3)
    assert price_df.shape == (3, 3)

    # Higher WACC should generally reduce EV
    assert (
        ev_df.loc[0.03, 0.07]
        > ev_df.loc[0.03, 0.09]
    )

    # Higher terminal growth should increase EV
    assert (
        ev_df.loc[0.04, 0.08]
        > ev_df.loc[0.02, 0.08]
    )
