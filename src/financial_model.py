import numpy as np
import pandas as pd
from utils.logging import logger

df = pd.DataFrame()


def calculate_avg_revenue_growth(isdf):
    revenue = isdf.data.loc["Sales"].astype(float)
    logger.info("Revenue::", revenue)
    valid_revenue = (
        revenue
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    start_revenue = valid_revenue.iloc[0]
    end_revenue = valid_revenue.iloc[-1]
    
    years = len(revenue) - 1

    if start_revenue <= 0 or end_revenue <= 0:
        return 0.03

    cagr = (end_revenue / start_revenue) ** (1 / years) - 1

    logger.info("Revenue CAGR:", cagr)

    return cagr

def forecast_income_stmt(isdf, bsdf, csdf,revenue_growth_override=None, operating_margin_override=None):
    start_year = max(isdf.data.columns.astype(int)) + 1
    end_year = start_year +5
    logger.info("----Start YR::", start_year, "::", end_year)
    if revenue_growth_override is not None:
        g = float(revenue_growth_override)
    else:
        g = calculate_avg_revenue_growth(isdf)
    #depreciation_rate = 0.10
    tax_rate = 0.21
    # Default assumptions if historical values are unavailable
    DEFAULT_COGS_PCT = 0.0
    DEFAULT_SGA_PCT = 0.0
    forecast = pd.DataFrame(index=range(start_year, end_year))
    revenue = isdf.data.loc["Sales"].astype(float)
    valid_revenue = (
        revenue
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    #start_revenue = valid_revenue.iloc[0]
    end_revenue = valid_revenue.iloc[-1]
    revenue_forecast = [end_revenue*((1+g)**i) for i in range(1,6)]
    logger.info(revenue_forecast)
    forecast["Revenue"] = revenue_forecast
    capex = csdf.data.loc["CapitalExpenditures"]
    sales = isdf.data.loc["Sales"]
    depreciation = isdf.data.loc["Depreciation"]
    logger.info("Capex::",capex, "Sales::", sales)
    capex_pct_sales = (
        capex / sales
    ).replace([np.inf, -np.inf], np.nan)

    avg_capex_pct = capex_pct_sales.dropna().tail(5).mean()
    avg_capex_pct = .01
    forecast['CapEx'] = (forecast["Revenue"] * avg_capex_pct)

    # Derive historical COGS if missing
    if "COGS" not in isdf.data.index:
        isdf.data.loc["COGS"] = np.nan

    historical_cogs = isdf.data.loc["COGS"].astype(float)

    if "GrossProfit" in isdf.data.index:
        gross_profit = isdf.data.loc["GrossProfit"].astype(float)

        derived_cogs = revenue - gross_profit

        # Use reported COGS where available.
        # Fill missing COGS using Revenue - Gross Profit.
        isdf.data.loc["COGS"] = historical_cogs.combine_first(
            derived_cogs
        )

    if "GrossProfit" not in isdf.data.index:
        isdf.data.loc["GrossProfit"] = np.nan

    isdf.data.loc["GrossProfit"] = (
        isdf.data.loc["GrossProfit"].combine_first(
            revenue - isdf.data.loc["COGS"]
        )
    )

    ppe = bsdf.data.loc["PropertyPlantEquipment"]
    logger.info("PPE:")
    logger.info(ppe)
    logger.info("Type:", type(ppe))
    logger.info("Index:", ppe.index.tolist())
    logger.info("Empty:", ppe.empty)
    if ppe is None or ppe.dropna().empty:
        beginning_ppe = 0.0
        avg_dep_rate = 0.0
    else:
        beginning_ppe = ppe.dropna().iloc[-1]

        # Historical depreciation rate
        average_ppe = ppe.mean()

        dep_rate = (
            depreciation / average_ppe
        ).replace([np.inf, -np.inf], np.nan)

        avg_dep_rate = dep_rate.dropna().tail(5).mean()


    for year in range(start_year, end_year):

        # Depreciation based on beginning PPE
        dep = beginning_ppe * avg_dep_rate

        # Your CapEx forecast
        capex_year = forecast.loc[year, "CapEx"]

        # Ending PPE
        ending_ppe = beginning_ppe + capex_year - dep

        forecast.loc[year, "Depreciation"] = dep

        # Next year's beginning PPE
        logger.info("---Ending PPE:", ending_ppe)
        beginning_ppe = ending_ppe
    
    lt_debt = bsdf.data.loc["LongTermDebt"]
    if lt_debt is None or lt_debt.dropna().empty:
        beginning_debt = 0.0
        interest_rate=0.03
        avg_interest_rate=0.03
    else:
        beginning_debt = lt_debt.dropna().iloc[-1]
        avg_debt = lt_debt.mean()

        interest_rate = (isdf.data.loc["InterestExpense"] / avg_debt).replace([np.inf, -np.inf], np.nan)

        avg_interest_rate = interest_rate.mean()

        for year in forecast.index:
            logger.info("YR::", year)
            interest_rate = avg_interest_rate
            forecast.loc[year, "InterestExpense"] = (beginning_debt * interest_rate)

    # Update debt for next year if you have a debt schedule
    #beginning_debt = forecast.loc[year, "LongTermDebt"]

    common_size = isdf.data.div(revenue, axis=1)

    common_size = common_size.replace(
        [np.inf, -np.inf], np.nan
    )

    common_size["Average"] = common_size.mean(axis=1)

    cogs_pct = common_size.loc["COGS", "Average"]
    sga_pct = common_size.loc["SGA", "Average"]

    gross_margin = (
        isdf.data.loc["GrossProfit"] / revenue
    ).replace([np.inf, -np.inf], np.nan)

    avg_gross_margin = gross_margin.dropna().tail(5).mean()
    
    # common_size = isdf.data.div(isdf.data.loc["Sales"], axis=1)
    # common_size = common_size.replace([np.inf, -np.inf], np.nan)
    # #operating_pct = common_size.drop(index=["Depreciation", "InterestExpense"], errors="ignore")
    # common_size["Average"] = common_size.mean(axis=1)
    # cogs_pct = common_size.loc["COGS", "Average"]
    # sga_pct = common_size.loc["SGA", "Average"]

    if pd.isna(cogs_pct):
        cogs_pct = DEFAULT_COGS_PCT

    if pd.isna(sga_pct):
        sga_pct = DEFAULT_SGA_PCT

    if isdf.data.loc["OperatingIncome"].isna().all():
        logger.info("-------In Operating Income calculation ------------------")
        components = isdf.data.loc[["Sales", "COGS", "SGA", "Depreciation"]]

        valid = components.notna().all(axis=0)

        calculated = (
            components.loc["Sales"]
            - components.loc["COGS"]
            - components.loc["SGA"]
            - components.loc["Depreciation"]
        )
        logger.info("-------calculated::", calculated)
        isdf.data.loc["OperatingIncome"] = calculated.where(valid)

    #operating_margin = (isdf.data.loc["OperatingIncome"] / isdf.data.loc["Sales"]).replace([np.inf, -np.inf], np.nan).dropna()
    #avg_operating_margin = operating_margin.mean()
    # forecast["COGS"] = (forecast["Revenue"] * cogs_pct )
    # forecast["SGA"] = (forecast["Revenue"] * sga_pct)
    
    # forecast["GrossProfit"] = (forecast["Revenue"] - forecast["COGS"] )
    
    # Forecast Gross Profit using historical gross margin
    forecast["GrossProfit"] = (
        forecast["Revenue"] * avg_gross_margin
    )

    # Derive forecast COGS
    forecast["COGS"] = (
        forecast["Revenue"] - forecast["GrossProfit"]
    )

    # Forecast SG&A
    forecast["SGA"] = (
        forecast["Revenue"] * sga_pct
    )
    #forecast["Depreciation"] = (forecast["PropertyPlantEquipment"] * depreciation_rate)
    forecast["OperatingIncome"] = (forecast["GrossProfit"] - forecast["SGA"] - forecast["Depreciation"])
    forecast["EBIT"] = (forecast["GrossProfit"] - forecast["SGA"] - forecast["Depreciation"])
    forecast["EBT"] = (forecast["EBIT"] - forecast["InterestExpense"])
    forecast["IncomeTax"] = (forecast["EBT"].clip(lower=0) * 0.21)
    forecast["NetIncome"] = (forecast["EBT"] - forecast["IncomeTax"])
    forecast["NOPAT"] = (forecast["EBIT"] * (1 - tax_rate))
    logger.info("---INC STMT----------------------------")
    logger.info(forecast.head(10))
    return forecast, avg_interest_rate



def forecast_balancesheet_stmt(bsdf, isdf, isfdf):

    logger.info("----------- In Balance Sheet -----------")

    # Forecast years come from the income statement forecast
    forecast_years = pd.Index(isfdf.index).astype(int)
    forecast = pd.DataFrame(index=forecast_years)

    # Convert historical series indexes to integer years
    def year_series(series):
        if series is None:
            return pd.Series(dtype=float)
        series = series.copy()
        series.index = series.index.astype(int)
        return pd.to_numeric(series, errors="coerce").dropna()


    def last_valid_value(series, default=0):

        series = pd.to_numeric(series, errors="coerce").dropna()

        if series.empty:
            return default

        return series.iloc[-1]

    # Calculate historical average working-capital ratios
    def average_ratio(numerator, denominator, multiplier=1):

        numerator = year_series(numerator)
        denominator = year_series(denominator)

        numerator, denominator = numerator.align(
            denominator, join="inner"
        )

        ratio = (
            numerator.abs() /
            denominator.abs()
        ) * multiplier

        ratio = ratio.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if ratio.empty:
            logger.info("WARNING: Unable to calculate historical working-capital ratio.")
            return np.nan

        return ratio.tail(5).mean()

    # Historical financial statement data
    ar = year_series(bsdf.data.loc["AccountsReceivable"])
    inventory = year_series(bsdf.data.loc["Inventory"])
    ap = year_series(bsdf.data.loc["AccountsPayable"])
    sales = year_series(isdf.data.loc["Sales"])
    cogs = year_series(isdf.data.loc["COGS"])

    # --------------------------------------------------
    # 1. Accounts Receivable - DSO
    # --------------------------------------------------

    avg_dso = average_ratio(ar, sales, 365)
    if pd.isna(avg_dso):
        logger.info("WARNING: DSO unavailable. Using fallback assumption.")
        avg_dso = 45  # Example assumption, not a universal default
    forecast["AccountsReceivable"] = (
        isfdf["Revenue"] * avg_dso / 365
    )

    # --------------------------------------------------
    # 2. Inventory - DSI
    # --------------------------------------------------

    avg_dsi = average_ratio(inventory, cogs, 365)
    if pd.isna(avg_dsi):
        logger.info("WARNING: DSO unavailable. Using fallback assumption.")
        avg_dsi = 45  # Example assumption, not a universal default
    forecast["Inventory"] = (
        isfdf["COGS"] * avg_dsi / 365
    )

    # --------------------------------------------------
    # 3. Accounts Payable - DPO
    # --------------------------------------------------

    avg_dpo = average_ratio(ap, cogs, 365)
    if pd.isna(avg_dpo):
        logger.info("WARNING: DSO unavailable. Using fallback assumption.")
        avg_dpo = 45  # Example assumption, not a universal default
    forecast["AccountsPayable"] = (
        isfdf["COGS"] * avg_dpo / 365
    )

    # --------------------------------------------------
    # 4. Other Current Assets
    # --------------------------------------------------

    cash = year_series(bsdf.data.loc["Cash"])
    current_assets = year_series(bsdf.data.loc["CurrentAssets"])

    # Calculate other current assets from historical balance sheet
    other_ca = (
        current_assets
        - cash
        - ar
        - inventory
    ).clip(lower=0)

    avg_other_ca = average_ratio(other_ca, sales)

    forecast["OtherCurrentAssets"] = (
        isfdf["Revenue"] * avg_other_ca
    )


    # --------------------------------------------------
    # 5. Other Current Liabilities
    # --------------------------------------------------

    current_liabilities = year_series(
        bsdf.data.loc["CurrentLiabilities"]
    )

    other_cl = (
        current_liabilities - ap
    ).clip(lower=0)

    avg_other_cl = average_ratio(other_cl, cogs)

    forecast["OtherCurrentLiabilities"] = (
        isfdf["COGS"] * avg_other_cl
    )

    # --------------------------------------------------
    # Total Current Liabilities
    # --------------------------------------------------

    forecast["CurrentLiabilities"] = (
        forecast["AccountsPayable"]
        + forecast["OtherCurrentLiabilities"]
    )

    # --------------------------------------------------
    # 4. Long-Term Debt
    # Constant debt assumption
    # --------------------------------------------------

    previous_debt = bsdf.data.loc[
        "LongTermDebt"
    ].dropna().iloc[-1]
    for year in forecast.index:

        new_borrowing = 0
        debt_repayment = 0

        ending_debt = (
            previous_debt
            + new_borrowing
            - debt_repayment
        )
        forecast.loc[year, "LongTermDebt"] = ending_debt

        previous_debt = ending_debt

    # --------------------------------------------------
    # 5. Stockholders' Equity
    # Retained earnings approach
    # --------------------------------------------------

    previous_equity = bsdf.data.loc[
        "StockholdersEquity"
    ].dropna().iloc[-1]

    for year in forecast.index:

        net_income = isfdf.loc[year, "NetIncome"]
        dividends = 0  # Explicit assumption

        ending_equity = (
            previous_equity
            + net_income
            - dividends
        )
        # ending_equity = (
        #     previous_equity
        #     + net_income
        #     - dividends_paid
        #     - share_repurchases
        # )
        forecast.loc[
            year, "StockholdersEquity"
        ] = ending_equity

        previous_equity = ending_equity

    # --------------------------------------------------
    # 6. Property, Plant & Equipment
    # Use forecast CapEx and Depreciation from IS forecast
    # --------------------------------------------------

    ppe = bsdf.data.loc[
        "PropertyPlantEquipment"
    ].dropna()
    if ppe is None or ppe.dropna().empty:
        beginning_ppe = 0.0
    else:
        beginning_ppe = ppe.iloc[-1]

    required_columns = ["CapEx", "Depreciation"]

    missing_columns = [
        col for col in required_columns
        if col not in isfdf.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing forecast columns: {missing_columns}"
        )

    for year in forecast.index:

        capex = abs(isfdf.loc[year, "CapEx"])
        depreciation = abs(
            isfdf.loc[year, "Depreciation"]
        )

        ending_ppe = (
            beginning_ppe
            + capex
            - depreciation
        )

        forecast.loc[
            year, "PropertyPlantEquipment"
        ] = ending_ppe

        beginning_ppe = ending_ppe

    # --------------------------------------------------
    # 7. Net Working Capital and Change in NWC
    # --------------------------------------------------

    forecast["NetWorkingCapital"] = (
        forecast["AccountsReceivable"]
        + forecast["Inventory"]
        + forecast["OtherCurrentAssets"]
        - forecast["AccountsPayable"]
        - forecast["OtherCurrentLiabilities"]
    )

    previous_nwc = (
        last_valid_value(ar)
        + last_valid_value(inventory)
        - last_valid_value(ap)
    )

    for year in forecast.index:

        current_nwc = forecast.loc[
            year, "NetWorkingCapital"
        ]

        forecast.loc[year, "ChangeNWC"] = (
            current_nwc - previous_nwc
        )

        previous_nwc = current_nwc

    # --------------------------------------------------
    # 8. Total Liabilities
    # Simplified: excludes other liabilities
    # --------------------------------------------------

    forecast["TotalLiabilities"] = (
        forecast["CurrentLiabilities"]
        + forecast["LongTermDebt"]
    )

    # --------------------------------------------------
    # 9. Total Liabilities and Equity
    # --------------------------------------------------

    forecast["TotalLiabilitiesEquity"] = (
        forecast["TotalLiabilities"]
        + forecast["StockholdersEquity"]
    )

    # --------------------------------------------------
    # 10. Cash as a balancing item
    # --------------------------------------------------
    other_assets = (
        forecast["AccountsReceivable"]
        + forecast["Inventory"]
        + forecast["OtherCurrentAssets"]
        + forecast["PropertyPlantEquipment"]
    )

    forecast["Cash"] = (
        forecast["TotalLiabilitiesEquity"]
        - other_assets
    )

    # --------------------------------------------------
    # Current Assets
    # --------------------------------------------------

    forecast["CurrentAssets"] = (
        forecast["Cash"]
        + forecast["AccountsReceivable"]
        + forecast["Inventory"]
        + forecast["OtherCurrentAssets"]
    )
    # --------------------------------------------------
    # 11. Total Assets and Balance Check
    # --------------------------------------------------

    # --------------------------------------------------
    # Current Assets
    # --------------------------------------------------

    forecast["CurrentAssets"] = (
        forecast["Cash"]
        + forecast["AccountsReceivable"]
        + forecast["Inventory"]
        + forecast["OtherCurrentAssets"]
    )


    # --------------------------------------------------
    # Total Assets
    # --------------------------------------------------

    forecast["TotalAssets"] = (
        forecast["CurrentAssets"]
        + forecast["PropertyPlantEquipment"]
    )

    forecast["BalanceCheck"] = (
        forecast["TotalAssets"]
        - forecast["TotalLiabilitiesEquity"]
    )


    logger.info("--- Forecast Balance Sheet ---")
    logger.info(forecast)

    if (forecast["Cash"] < 0).any():
        logger.info(
            "WARNING: Negative cash forecast. "
            "Review financing and operating assumptions."
        )

    return forecast

def forecast_cashflow_stmt(bsdf, isdf, csdf, isfdf, bs_forecast):

    logger.info("------------- In Cash Flow ----------------------")

    # Use the forecast years from the income statement
    forecast_years = pd.Index(isfdf.index).astype(int)

    forecast = pd.DataFrame(index=forecast_years)

    # --------------------------------------------------
    # Helper functions
    # --------------------------------------------------

    def get_last_valid(df, concept):
        """Get the latest available historical value."""
        if concept not in df.index:
            return 0.0

        values = pd.to_numeric(df.loc[concept], errors="coerce").dropna()

        return float(values.iloc[-1]) if not values.empty else 0.0

    def get_historical_ratio(concept, base_concept="Sales"):
        """
        Calculate historical average of a cash flow item
        as a percentage of revenue.
        """
        if concept not in csdf.data.index:
            return 0.0

        if base_concept not in isdf.data.index:
            return 0.0

        numerator = pd.to_numeric(
            csdf.data.loc[concept], errors="coerce"
        )

        denominator = pd.to_numeric(
            isdf.data.loc[base_concept], errors="coerce"
        )

        numerator, denominator = numerator.align(
            denominator, join="inner"
        )

        ratios = (
            numerator.abs() / denominator.abs()
        ).replace([np.inf, -np.inf], np.nan).dropna()

        return float(ratios.tail(5).mean()) if not ratios.empty else 0.0

    # --------------------------------------------------
    # 1. Opening Working Capital Balances
    # --------------------------------------------------

    beg_ar = get_last_valid(bsdf.data, "AccountsReceivable")
    beg_inventory = get_last_valid(bsdf.data, "Inventory")
    beg_ap = get_last_valid(bsdf.data, "AccountsPayable")

    beg_other_ca = get_last_valid(
        bsdf.data, "OtherCurrentAssets"
    )

    beg_other_cl = get_last_valid(
        bsdf.data, "OtherCurrentLiabilities"
    )

    # --------------------------------------------------
    # 2. Opening Cash
    # --------------------------------------------------

    previous_cash = get_last_valid(bsdf.data, "Cash")

    # --------------------------------------------------
    # 3. Historical assumptions
    # --------------------------------------------------

    sbc_ratio = get_historical_ratio(
        "ShareBasedCompensation"
    )

    interest_paid_ratio = get_historical_ratio(
        "InterestPaid"
    )

    # --------------------------------------------------
    # 4. Cash Flow from Operating Activities
    # --------------------------------------------------

    for year in forecast.index:

        revenue = isfdf.loc[year, "Revenue"]

        net_income = isfdf.loc[year, "NetIncome"]

        depreciation = abs(
            isfdf.loc[year, "Depreciation"]
        )

        # Stock-based compensation: historical average
        # as a percentage of revenue
        sbc = revenue * sbc_ratio

        forecast.loc[year, "ShareBasedCompensation"] = sbc

        # Interest paid is a supplementary disclosure.
        # Do NOT subtract it again from CFO because
        # Net Income already includes interest expense.
        interest_paid = (
            revenue * interest_paid_ratio
        )

        forecast.loc[year, "InterestPaid"] = interest_paid

        # ----------------------------------------------
        # Working Capital Cash Flow Adjustments
        # ----------------------------------------------

        end_ar = bs_forecast.loc[
            year, "AccountsReceivable"
        ]

        end_inventory = bs_forecast.loc[
            year, "Inventory"
        ]

        end_ap = bs_forecast.loc[
            year, "AccountsPayable"
        ]

        end_other_ca = bs_forecast.loc[
            year, "OtherCurrentAssets"
        ] if "OtherCurrentAssets" in bs_forecast.columns else 0

        end_other_cl = bs_forecast.loc[
            year, "OtherCurrentLiabilities"
        ] if "OtherCurrentLiabilities" in bs_forecast.columns else 0

        # Cash flow impact: increase in AR is negative
        change_ar = beg_ar - end_ar

        # Cash flow impact: increase in inventory is negative
        change_inventory = beg_inventory - end_inventory

        # Cash flow impact: increase in AP is positive
        change_ap = end_ap - beg_ap

        # Other operating working capital adjustments
        change_other_wc = (
            beg_other_ca - end_other_ca
            + end_other_cl - beg_other_cl
        )

        forecast.loc[
            year, "ChangeInAccountsReceivable"
        ] = change_ar

        forecast.loc[
            year, "ChangeInInventory"
        ] = change_inventory

        forecast.loc[
            year, "ChangeInAccountsPayable"
        ] = change_ap

        forecast.loc[
            year, "ChangeInOtherWorkingCapital"
        ] = change_other_wc

        # ----------------------------------------------
        # Net Cash from Operating Activities
        # ----------------------------------------------

        cfo = (
            net_income
            + depreciation
            + sbc
            + change_ar
            + change_inventory
            + change_ap
            + change_other_wc
        )

        forecast.loc[
            year, "NetCashfromOperatingActivities"
        ] = cfo

        # Update opening balances for next forecast year
        beg_ar = end_ar
        beg_inventory = end_inventory
        beg_ap = end_ap
        beg_other_ca = end_other_ca
        beg_other_cl = end_other_cl

    # --------------------------------------------------
    # 5. Cash Flow from Investing Activities
    # --------------------------------------------------

    if "CapEx" not in isfdf.columns:
        raise ValueError(
            "CapEx is missing from income statement forecast."
        )

    # CapEx is treated as a positive expenditure amount
    capex = isfdf["CapEx"].abs()

    # Both are aliases for the same expenditure.
    # Do not add these two columns together.
    forecast["PaymentsforPPE"] = -capex
    forecast["CapitalExpenditures"] = -capex

    # Other investing activities assumed zero for now
    forecast["NetCashfromInvestingActivities"] = -capex

    # --------------------------------------------------
    # 6. Cash Flow from Financing Activities
    # --------------------------------------------------

    # These are explicit assumptions.
    # Borrowing and repayment should eventually come
    # from your debt schedule.
    beg_nlb = get_last_valid(csdf.data, "NewLongTermBorrowing")
    df['NewBorrowing'] = csdf.data.loc['NewLongTermBorrowing']
    growth = df["NewBorrowing"].pct_change()

    growth = growth.replace([np.inf, -np.inf], np.nan)

    g = growth.mean()
    borrowing_forecast = [beg_nlb*((1+g)**i) for i in range(1,6)]
    forecast["NewLongTermBorrowing"] = borrowing_forecast

    # Positive debt repayment amount is converted to
    # negative cash flow below.
    beg_repay = get_last_valid(csdf.data, "Reductionsoflongtermdebt")
    df['dbtrepay'] = csdf.data.loc["Reductionsoflongtermdebt"]
    repay_rate = df['dbtrepay'].pct_change()
    repay_rate = repay_rate.replace([np.inf, -np.inf], np.nan)
    repay_forecat = [beg_repay*((1+g)**i) for i in range(1,6)]
    forecast["Reductionsoflongtermdebt"] = repay_forecat

    # Positive amounts represent distributions/outflows
    beg_div = get_last_valid(csdf.data, "DividendsPaid")
    df['dividents'] = csdf.data.loc["DividendsPaid"]
    div_rate = df['dividents'].pct_change()
    div_rate = div_rate.replace([np.inf, -np.inf], np.nan)
    div_forecast = [beg_div*((1+g)**i) for i in range(1,6)]
    forecast["DividendsPaid"] = div_forecast

    forecast["PaymentsForRepurchaseOfCommonStock"] = 0.0

    # Convert financing outflows to negative cash flows
    forecast["CFF"] = (
        forecast["NewLongTermBorrowing"]
        - forecast["Reductionsoflongtermdebt"]
        - forecast["DividendsPaid"]
        - forecast["PaymentsForRepurchaseOfCommonStock"]
    )

    # --------------------------------------------------
    # 7. Net Cash Flow
    # --------------------------------------------------

    forecast["NetCashfromFinancingActivities"] = forecast["CFF"]

    forecast["NetChangeInCash"] = (
        forecast["NetCashfromOperatingActivities"]
        + forecast["NetCashfromInvestingActivities"]
        + forecast["NetCashfromFinancingActivities"]
    )

    forecast["ChangeInCash"] = forecast["NetChangeInCash"]

    # --------------------------------------------------
    # 8. Ending Cash Balance
    # --------------------------------------------------

    for year in forecast.index:

        ending_cash = (
            previous_cash
            + forecast.loc[year, "NetChangeInCash"]
        )

        forecast.loc[year, "EndingCash"] = ending_cash

        previous_cash = ending_cash

    # --------------------------------------------------
    # 9. Update Balance Sheet Cash
    # --------------------------------------------------

    bs_forecast["Cash"] = forecast["EndingCash"]

    # --------------------------------------------------
    # 10. Recalculate Current Assets and Total Assets
    # --------------------------------------------------

    other_ca = (
        bs_forecast["OtherCurrentAssets"]
        if "OtherCurrentAssets" in bs_forecast.columns
        else 0
    )

    forecast["CurrentAssets"] = (
        bs_forecast["Cash"]
        + bs_forecast["AccountsReceivable"]
        + bs_forecast["Inventory"]
        + other_ca
    )

    bs_forecast["CurrentAssets"] = forecast["CurrentAssets"]

    bs_forecast["TotalAssets"] = (
        bs_forecast["CurrentAssets"]
        + bs_forecast["PropertyPlantEquipment"]
    )

    # --------------------------------------------------
    # 11. Balance Sheet Check
    # --------------------------------------------------

    bs_forecast["BalanceCheck"] = (
        bs_forecast["TotalAssets"]
        - bs_forecast["TotalLiabilitiesEquity"]
    )

    # --------------------------------------------------
    # 12. Display Results
    # --------------------------------------------------

    logger.info("\n--- Cash Flow Forecast ---")
    logger.info(forecast.T)

    logger.info("\n--- Updated Balance Sheet Forecast ---")
    logger.info(bs_forecast.T)

    if (forecast["EndingCash"] < 0).any():
        logger.info("WARNING: Negative ending cash. Review financing assumptions.")

    if not np.allclose(
        bs_forecast["BalanceCheck"].fillna(0),
        0,
        atol=1
    ):
        logger.info("WARNING: Balance Sheet does not balance.")

    return forecast
