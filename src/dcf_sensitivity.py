
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.financial_model import forecast_income_stmt, forecast_balancesheet_stmt

def calculate_ev(
    fcff,
    wacc,
    terminal_growth
):
    """
    Calculate Enterprise Value from projected FCFF.
    """

    fcff = np.asarray(fcff, dtype=float)

    if len(fcff) == 0 or not np.isfinite(fcff).all():
        return np.nan

    if wacc <= terminal_growth or wacc <= -1:
        return np.nan

    periods = np.arange(1, len(fcff) + 1)

    pv_fcff = np.sum(
        fcff / (1 + wacc) ** periods
    )

    terminal_value = (
        fcff[-1] * (1 + terminal_growth)
        / (wacc - terminal_growth)
    )

    pv_terminal = (
        terminal_value / (1 + wacc) ** len(fcff)
    )

    return pv_fcff + pv_terminal


def calculate_ev_sensitivity(
    fcff,
    wacc_range,
    growth_range,
    cash,
    debt,
    shares
):
    """
    WACC vs Terminal Growth sensitivity.

    Returns:
        EV DataFrame
        Intrinsic Value DataFrame
    """

    ev_results = pd.DataFrame(
        index=growth_range,
        columns=wacc_range,
        dtype=float
    )

    price_results = pd.DataFrame(
        index=growth_range,
        columns=wacc_range,
        dtype=float
    )

    for growth in growth_range:
        for wacc in wacc_range:

            ev = calculate_ev(
                fcff,
                wacc,
                growth
            )

            ev_results.loc[growth, wacc] = ev

            if (
                np.isfinite(ev)
                and shares is not None
                and shares > 0
            ):
                equity_value = ev - debt + cash

                price_results.loc[
                    growth, wacc
                ] = equity_value / shares

    return ev_results, price_results


def calculate_scenario_fcff(
    forecast_is,
    forecast_bs
):
    """
    Calculate FCFF using the scenario income
    statement and balance sheet forecasts.
    """

    fcff = (
        forecast_is["NOPAT"]
        + forecast_is["Depreciation"]
        - forecast_is["CapEx"]
        - forecast_bs["ChangeNWC"]
    )

    return fcff


def calculate_growth_margin_sensitivity(
    isdf,
    bsdf,
    csdf,
    wacc,
    terminal_growth,
    revenue_growth_range,
    operating_margin_range,
    cash,
    debt,
    shares
):
    """
    Revenue Growth vs Operating Margin sensitivity.

    Rebuilds income statement, balance sheet
    and FCFF for every scenario.
    """

    ev_results = pd.DataFrame(
        index=operating_margin_range,
        columns=revenue_growth_range,
        dtype=float
    )

    price_results = pd.DataFrame(
        index=operating_margin_range,
        columns=revenue_growth_range,
        dtype=float
    )

    for margin in operating_margin_range:

        for growth in revenue_growth_range:

            # 1. Forecast income statement
            forecast_is, avg_interest_rate = (
                forecast_income_stmt(
                    isdf,
                    bsdf,
                    csdf,
                    revenue_growth_override=growth,
                    operating_margin_override=margin
                )
            )

            # 2. Forecast balance sheet
            forecast_bs = forecast_balancesheet_stmt(
                bsdf,
                isdf,
                forecast_is
            )

            # 3. Calculate scenario FCFF
            scenario_fcff = calculate_scenario_fcff(
                forecast_is,
                forecast_bs
            )

            # 4. Calculate Enterprise Value
            ev = calculate_ev(
                scenario_fcff,
                wacc,
                terminal_growth
            )

            ev_results.loc[
                margin, growth
            ] = ev

            # 5. Calculate intrinsic value per share
            if (
                np.isfinite(ev)
                and shares is not None
                and shares > 0
            ):
                price_results.loc[
                    margin, growth
                ] = (
                    ev - debt + cash
                ) / shares

    return ev_results, price_results


def plot_sensitivity_heatmap(
    df,
    ticker,
    title,
    x_label,
    y_label,
    value_label,
    scale=1e9
):
    """
    Plot sensitivity analysis heatmap.
    """

    fig, ax = plt.subplots(figsize=(11, 7))

    plot_df = df.astype(float) / scale

    sns.heatmap(
        plot_df,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        linewidths=0.5,
        mask=plot_df.isna(),
        cbar_kws={"label": value_label},
        ax=ax
    )

    ax.set_title(
        f"{ticker} - {title}",
        fontsize=14
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    fig.tight_layout()

    return fig
