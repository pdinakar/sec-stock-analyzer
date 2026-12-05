import pandas as pd


def calculate_fcf(bs, isdf, cs):

    cfo = cs.data.loc['NetCashfromOperatingActivities'].iloc[-1]

    capex = cs.data.loc['CapitalExpenditures'].iloc[-1]

    return cfo - abs(capex)

def calculate_fcff(is_forecast, bs_forecast):
    print("IS Forecast DF::")
    print("Index:", is_forecast.index.tolist())
    print("Columns:", is_forecast.columns.tolist())
    print(is_forecast)

    start_year = int(is_forecast.index.min())
    end_year = int(is_forecast.index.max()) + 1
    print("st_yr::", start_year,"::", end_year)
    forecast = pd.DataFrame(index=range(start_year, end_year))
    #tax_rate = 0.21
    forecast["FCFF"] = (
        is_forecast["NOPAT"]
        + is_forecast["Depreciation"]
        - is_forecast["CapEx"]
        - bs_forecast["ChangeNWC"]
    )
    return forecast


def calculate_wacc(market_cap,
    total_debt,
    beta,
    risk_free_rate,
    cost_of_equity,
    cost_of_debt,
    tax_rate):
    print("---calc wacc::", market_cap,"::",total_debt)
    """ Share price × shares outstanding is market_cap"""
    cost_of_equity = (risk_free_rate +  beta * cost_of_equity)
    total_capital = market_cap + total_debt
    print("---calc wacc eq-cap::", cost_of_equity,"::",total_capital)
    equity_weight = market_cap / total_capital
    debt_weight = total_debt / total_capital
    print("--calc wacc wt::", equity_weight,"::", debt_weight)
    wacc = (equity_weight * cost_of_equity +  debt_weight * cost_of_debt * (1 - tax_rate))
    print("---calc wacc -wacc::", wacc)
    return wacc

def calculate_dcf(fcf, wacc, terminal_growth):
    fcf = fcf.copy()
    fcf["DiscountFactor"] = [
        1 / (1 + wacc) ** year
        for year in range(1, 6)
    ]

    fcf["PV_FCFF"] = (
        fcf["FCFF"] * fcf["DiscountFactor"]
    )

    print("-------------FCF::",fcf)
    return fcf

def calculate_enterprise_value(bs, market_cap):
    """
    Enterprise Value = Market Capitalization
                       + Total Debt
                       + Preferred Equity
                       + Minority Interest
                       - Cash & Cash Equivalents
    """

    cash = bs.data.loc['Cash'].iloc[-1]
    debt = bs.data.loc['Liabilities'].iloc[-1]

    enterprise_value = (
        market_cap
        + debt
        - cash
    )

    return enterprise_value

def calculate_intrinsic_value(
    bs,
    fcf,
    growth_rate,
    discount_rate,
    terminal_growth_rate,
    projection_years=5
):
    """
    Calculate intrinsic enterprise value using a simple DCF.
    """

    projected_fcf = []
    if fcf is None:
        fcf = 0.0
    current_fcf = fcf

    for year in range(1, projection_years + 1):

        current_fcf = current_fcf * (1 + growth_rate)

        projected_fcf.append(current_fcf)

    # Present value of projected FCF
    pv_fcf = sum(
        fcf_value / ((1 + discount_rate) ** year)
        for year, fcf_value in enumerate(projected_fcf, start=1)
    )

    # Terminal value
    terminal_fcf = projected_fcf[-1] * (
        1 + terminal_growth_rate
    )

    terminal_value = (
        terminal_fcf
        / (discount_rate - terminal_growth_rate)
    )

    pv_terminal_value = (
        terminal_value
        / ((1 + discount_rate) ** projection_years)
    )

    enterprise_value = pv_fcf + pv_terminal_value
    equity_value = (enterprise_value - bs.data.loc['Liabilities'].iloc[-1] + bs.data.loc['Cash'].iloc[-1])

    return equity_value, enterprise_value


def calculate_intrinsic_value_per_share(
    fcf,
    growth_rate,
    discount_rate,
    terminal_growth_rate,
    debt,
    cash,
    shares_outstanding,
    projection_years=5
):

    enterprise_value = calculate_intrinsic_value(
        fcf,
        growth_rate,
        discount_rate,
        terminal_growth_rate,
        projection_years
    )

    equity_value = (
        enterprise_value
        - debt
        + cash
    )

    intrinsic_value_per_share = (
        equity_value / shares_outstanding
    )

    return intrinsic_value_per_share

def calculate_roic(bs, isdf, tax_rate=0.21):
    """
    Calculate ROIC.

    ROIC = NOPAT / Invested Capital
    NOPAT = EBIT * (1 - tax rate)

    if ROIC > WACC then company is earning a return above its estimated cost of capital
    """

    ebit = isdf.data.loc['OperatingIncome'].iloc[-1]
    debt_series = bs.data.loc["LongTermDebt"].dropna()

    debt = debt_series.iloc[-1] if not debt_series.empty else 0
    #debt = bs.data.loc['Liabilities'].iloc[-1]
    #equity = bs.data.loc['StockholdersEquity'].iloc[-1]
    equity_series = bs.data.loc['StockholdersEquity'].dropna()
    equity = equity_series.iloc[-1] if not equity_series.empty else 0

    #cash = bs.data.loc['Cash'].iloc[-1]
    cash_series = bs.data.loc['Cash'].dropna()
    cash = cash_series.iloc[-1] if not cash_series.empty else 0

    nopat = ebit * (1 - tax_rate)

    invested_capital = (
        debt
        + equity
        - cash
    )

    roic = nopat / invested_capital

    return roic