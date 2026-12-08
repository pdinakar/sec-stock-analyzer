import gradio as gr
import numpy as np
import pandas as pd
import yfinance as yf
from src.build_financial_statements import (
    BALANCE_SHEET_CONCEPTS,
    CASH_FLOW_CONCEPTS,
    INCOME_STATEMENT_CONCEPTS,
    build_financial_statement,
    build_xbrl_financial_statement,
)
from src.facts_xbrl_parser import FACT_CONCEPT_MAP
from src.financial_model import (
    calculate_avg_revenue_growth,
    forecast_balancesheet_stmt,
    forecast_cashflow_stmt,
    forecast_income_stmt,
)
from src.findf_agent import create_financial_agent
from src.charts import create_charts
from src.rag_app import analyze_stock, run_rag_pipeline
from src.ratios import MMR_FETCH_K, MMR_LAMBDA, RETRIEVAL_K, calculate_ratios
from src.sec_client import facts_download_from_sec, get_sp500_tickers, edgar_xbrl_filings
from src.valuation import (
    calculate_dcf,
    calculate_fcff,
    calculate_roic,
)

from src.dcf_sensitivity import (
    calculate_ev_sensitivity,
    calculate_growth_margin_sensitivity,
    calculate_scenario_fcff,
    plot_sensitivity_heatmap
)

from src.financial_model import (
    forecast_income_stmt,
    forecast_balancesheet_stmt
)

from utils.logging import logger

tickers = []
model_name = "gpt-4o"

sector_tickers = get_sp500_tickers()



def run_sensitivity_analysis(
    ticker,
    isdf,
    bsdf,
    csdf,
    wacc,
    terminal_growth,
    cash,
    debt,
    shares,
    wacc_min,
    wacc_max,
    growth_min,
    growth_max,
    revenue_min,
    revenue_max,
    margin_min,
    margin_max
):

    # Generate sensitivity ranges
    wacc_range = np.linspace(
        wacc_min, wacc_max, 7
    )

    growth_range = np.linspace(
        growth_min, growth_max, 7
    )

    revenue_growth_range = np.linspace(
        revenue_min, revenue_max, 7
    )

    operating_margin_range = np.linspace(
        margin_min, margin_max, 7
    )

    # ------------------------------------------------
    # 1. Generate base financial forecast
    # ------------------------------------------------

    forecast_is, avg_interest_rate = (
        forecast_income_stmt(
            isdf, bsdf, csdf
        )
    )

    forecast_bs = forecast_balancesheet_stmt(
        bsdf,
        isdf,
        forecast_is
    )

    base_fcff = calculate_scenario_fcff(
        forecast_is,
        forecast_bs
    )

    # ------------------------------------------------
    # 2. WACC vs Terminal Growth
    # ------------------------------------------------

    ev_wacc, price_wacc = calculate_ev_sensitivity(
        base_fcff,
        wacc_range,
        growth_range,
        cash,
        debt,
        shares
    )

    # ------------------------------------------------
    # 3. Revenue Growth vs Operating Margin
    # ------------------------------------------------

    ev_growth, price_growth = (
        calculate_growth_margin_sensitivity(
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
        )
    )

    # ------------------------------------------------
    # 4. Generate four heatmaps
    # ------------------------------------------------

    fig1 = plot_sensitivity_heatmap(
        ev_wacc,
        ticker,
        "WACC vs Terminal Growth - EV",
        "WACC",
        "Terminal Growth",
        "EV ($ Billions)"
    )

    fig2 = plot_sensitivity_heatmap(
        price_wacc,
        ticker,
        "WACC vs Terminal Growth - Intrinsic Value",
        "WACC",
        "Terminal Growth",
        "Value Per Share ($)",
        scale=1
    )

    fig3 = plot_sensitivity_heatmap(
        ev_growth,
        ticker,
        "Revenue Growth vs Operating Margin - EV",
        "Revenue Growth",
        "Operating Margin",
        "EV ($ Billions)"
    )

    fig4 = plot_sensitivity_heatmap(
        price_growth,
        ticker,
        "Revenue Growth vs Operating Margin - Intrinsic Value",
        "Revenue Growth",
        "Operating Margin",
        "Value Per Share ($)",
        scale=1
    )

    return fig1, fig2, fig3, fig4


def get_valuation_data(ticker, bs, isdf, cs):
    """ 
    Calculate Enterprise Value, it involves calculating ROIC, FCF, DCF, WACC for a given ticker symbol
    """
    logger.info("--------------------------Valuation Starts----------------------------")
    stock = yf.Ticker(ticker)

    info = stock.info
    current_price = info.get("currentPrice", np.nan)
    shares_outstanding = info.get("sharesOutstanding", isdf.data.loc['SharesOutstanding'].mean())
    market_cap = info.get("marketCap", (current_price * shares_outstanding))
    beta = info.get("beta", np.nan)
    logger.info("-----------------SO---::", isdf.data.loc['SharesOutstanding'].mean()," :", shares_outstanding)
    # -----------------------------
    # Financial statement values
    # -----------------------------

    cash_series = bs.data.loc['Cash'].dropna()
    cash = cash_series.iloc[-1] if not cash_series.empty else 0

    debt_series = bs.data.loc["LongTermDebt"].dropna()

    debt = debt_series.iloc[-1] if not debt_series.empty else 0
    logger.info("------------ Debt::", debt)
    equity_series = bs.data.loc['StockholdersEquity'].dropna()
    equity_series.iloc[-1] if not equity_series.empty else 0

   
    # -----------------------------
    # FCF
    # -----------------------------

    isf_df, _avg_int_rate = forecast_income_stmt(isdf, bs, cs)
    bsf_df=forecast_balancesheet_stmt(bs, isdf, isf_df)
    forecast_cashflow_stmt(bs, isdf, cs, isf_df, bsf_df)
    f_df = calculate_fcff(isf_df, bsf_df)

    logger.info("-------------------------FCFF::")
    logger.info(f_df)
    # cfo = cs.data.loc['NetCashfromOperatingActivities'].iloc[-1]
    
    # capex = cs.data.loc['CapitalExpenditures'].iloc[-1]


    # fcf = cfo - abs(capex)
    # logger.info("FCF::", fcf,"::", capex,"::",cfo)

    # -----------------------------
    # Assumptions
    # -----------------------------

    tax_rate = 0.21
    sp_market_rate = 0.082
    risk_free_rate=0.04

    growth_rate = calculate_avg_revenue_growth(isdf)
    terminal_growth_rate = 0.03

    #projection_years = 5

    # -----------------------------
    # WACC
    # -----------------------------

    total_capital = market_cap + debt
    logger.info("------TC::", total_capital," ::", market_cap," SO::", shares_outstanding)
    equity_weight = market_cap / total_capital
    debt_weight = debt / total_capital
    cost_of_equity = (risk_free_rate + beta * (sp_market_rate-risk_free_rate))
    logger.info("---------------CE::", cost_of_equity)
    avg_debt = debt_series.tail(2).mean()
    intexp_series = isdf.data.loc["InterestExpense"].dropna()
    intexp = intexp_series.iloc[-1] if not intexp_series.empty else 0
    cost_of_debt = abs(intexp/avg_debt)
    logger.info("------Wacc calculations::",equity_weight,"::",cost_of_equity,"::",debt_weight,"::",avg_debt,"::",cost_of_debt)
    wacc = (equity_weight * cost_of_equity  + debt_weight * cost_of_debt * (1 - tax_rate))
    logger.info("-------WACC::", wacc)
    # Example assumptions
    #cost_of_equity = 0.10
    #cost_of_debt = 0.06
    
    
    dcf = calculate_dcf(f_df, wacc, terminal_growth_rate)
    logger.info("----------------DCF--------------------")
    logger.info(dcf)
    terminal_fcff = dcf["FCFF"].iloc[-1] * (1 + terminal_growth_rate)
    terminal_value = ( terminal_fcff / (wacc - terminal_growth_rate))
    terminal_pv = ( terminal_value * dcf["DiscountFactor"].iloc[-1])
    enterprise_value = ( dcf["PV_FCFF"].sum() + terminal_pv)
    logger.info("------Enterprise value::", enterprise_value,"::", shares_outstanding)
    # -----------------------------
    # Equity Value
    # -----------------------------
    equity_value = (enterprise_value - debt + cash)

    intrinsic_value_per_share = equity_value / shares_outstanding
    
    # -----------------------------
    # ROIC
    # -----------------------------

    roic = calculate_roic(bs, isdf, tax_rate=0.21)

    # -----------------------------
    # Upside / Downside
    # -----------------------------

    if current_price and intrinsic_value_per_share:

        upside = (
            intrinsic_value_per_share / current_price
        ) - 1

    else:
        upside = np.nan

    # -----------------------------
    # ROIC spread
    # -----------------------------

    roic_spread = roic - wacc

    valuation = pd.DataFrame({
        "Metric": [
            "Current Price",
            "Intrinsic Value",
            "ROIC",
            "WACC",
            "Growth Rate",
            "Terminal Growth",
            "Enterprise Value",
            "Equity Value",
            "Upside / Downside",
            "ROIC - WACC",
            "Market Cap",
            "Free Cash Flow",
        ],

        "Value": [
            current_price,
            intrinsic_value_per_share,
            roic,
            wacc,
            growth_rate,
            terminal_growth_rate,
            enterprise_value,
            equity_value,
            upside,
            roic_spread,
            market_cap,
            f_df,
        ]
    })

    return valuation, {
        "cash": cash,
        "debt": debt,
        "shares": shares_outstanding,
        "wacc": wacc,
        "terminal_growth": terminal_growth_rate,
    }

def display_financial_statemnts(ticker, bs, isdf, cs):
    isf_df, _avg_int_rate = forecast_income_stmt(isdf, bs, cs)
    bsf_df=forecast_balancesheet_stmt(bs, isdf, isf_df)
    csf_df = forecast_cashflow_stmt(bs, isdf, cs, isf_df, bsf_df)
    return isf_df, bsf_df, csf_df


def get_ratios(ticker):
    """Download SEC data and calculate financial ratios."""
    
    stmts = facts_download_from_sec(ticker)
    #bs_df = facts_df_normalize(stmts['balance_sheet'])
    #is_df = facts_df_normalize(stmts['income_statement'])
    # cs_df = facts_df_normalize(stmts['cash_flow'])

    bs_df = stmts['balance_sheet']
    is_df = stmts['income_statement']
    stmts['cash_flow']
    # is_df, bs_df, cs_df = edgar_xbrl_filings(ticker)
    # all_facts = pd.concat(
    #             [
    #                 bs_df,
    #                 cs_df
    #             ],
    #             ignore_index=True
    #         )
    all_facts = pd.concat(
        [
            stmts["balance_sheet"],
            stmts["cash_flow"]
        ],
        ignore_index=True
    )
    # bs = fact_build_balance_sheet(bs_df)
    # isdf = fact_build_incomestatement_sheet(is_df)
    # cs = fact_build_cashflow_sheet(cs_df)
    logger.info("------cs_df::", bs_df[bs_df["concept"] == "Depreciation"])
    bs = build_financial_statement(
                        facts_df=bs_df,
                        statement_type="balance_sheet",
                        required_concepts=BALANCE_SHEET_CONCEPTS,
                        concept_map=FACT_CONCEPT_MAP
        )
    isdf = build_financial_statement(
                        facts_df=is_df,
                        statement_type="income_statement",
                        required_concepts=INCOME_STATEMENT_CONCEPTS,
                        concept_map=FACT_CONCEPT_MAP
        )
    cs = build_financial_statement(
                        facts_df=all_facts,
                        statement_type="cash_flow",
                        required_concepts=CASH_FLOW_CONCEPTS,
                        concept_map=FACT_CONCEPT_MAP
        )
    
    logger.info("----------------------------------------------------")
    logger.info(type(cs.data))
    logger.info(cs.data.columns.tolist())
    logger.info(cs.data.head().to_string())
    logger.info("----------------------------------------------------")
    # Calculate ratios
    ratios = calculate_ratios(ticker, bs, isdf, cs)
    logger.info("---FIN RAT::",ratios)
    # Format for Gradio
    ratios = ratios.T
    ratios.index.name = "Ratio"
    ratios = ratios.reset_index()

    logger.info(ratios)
    valuation, valuation_inputs = get_valuation_data(ticker, bs, isdf, cs)
    sensitivity_data = {"isdf": isdf, "bsdf": bs,  "csdf": cs, **valuation_inputs,}
    idf, bdf, cdf = display_financial_statemnts(ticker, bs, isdf, cs)
    #valuation = get_valuation_data(ticker, bdf, idf, cdf)

    idf=idf.rename(columns={"Revenue": "Sales"})
    combined = pd.concat([isdf.data.T, idf], axis=0, sort=False)
    idf = combined.T
    idf.index.name = "Income Statement"
    idf = idf.reset_index()

    bdf=bdf.rename(columns={"TotalAssets": "Assets", 
                "TotalLiabilities":"Liabilities",
                "PPE":"PropertyPlantEquipment",
                "Equity":"StockholdersEquity",
                "TotalLiabilitiesEquity":"LiabilitiesandEquity"})
    combined = pd.concat([bs.data.T, bdf], axis=0, sort=False)
    bdf = combined.T
    bdf.index.name = "Balance Sheet"
    bdf = bdf.reset_index()

    cdf=cdf.rename(columns={"CFO": "NetCashfromOperatingActivities", 
                "Dividends":"DividendsPaid",
                "DebtRepayment":"Reductionsoflongtermdebt"})
    combined = pd.concat([cs.data.T, cdf], axis=0, sort=False)
    cdf = combined.T
    cdf.index.name = "cash Flow Statement"
    cdf = cdf.reset_index()
    return ratios,valuation, idf, bdf, cdf, sensitivity_data

def get_ai_opinion(ticker, model_name, ratio_df, val_df):
    logger.info("-----------------AI Opinion--------------------")
    logger.info("VAL_df::", val_df)
    logger.info("Ratios::", ratio_df)
    logger.info("------------------------------------------------")
    financial_agent = create_financial_agent(model_name, ratio_df, val_df)
    quest = f"""
                You are an equity research analyst.

                Analyze {ticker} ONLY.

                Use the supplied financial calculations and retrieved SEC
                10-K Item 7 documents to evaluate this company.

                Do not reference any other ticker or company.
                If retrieved documents belong to another company, ignore them.

                You have access to two pandas DataFrames:

                df1: Financial ratios and historical financial metrics.
                df2: DCF valuation analysis and valuation assumptions.

                IMPORTANT INSTRUCTIONS:
                    Do not rely exclusively on df2.head().

                    Inspect the complete df2 DataFrame when performing
                    valuation analysis.

                    Use df2.to_string() or df2.head(20) or appropriate filtering
                    to retrieve specific valuation metrics.

                    1. Always inspect df2 for valuation metrics.
                    2. Identify the following metrics:
                    - Current Price
                    - Enterprise Value
                    - Equity Value
                    - Intrinsic Value / Share
                    - Upside / Downside
                    - WACC
                    - Growth Rate
                    - Terminal Growth
                    - ROIC
                    - ROIC - WACC

                    3. Never claim that intrinsic value is unavailable
                    without first checking df2.

                    4. If Intrinsic Value / Share is available,
                    explicitly compare it against Current Price.

                    5. If Upside / Downside is available, use that
                    value to explain the valuation.

                    6. Do not invent missing valuation metrics.

                    7. Distinguish between calculated valuation metrics
                    and assumptions used in the DCF model.

                Perform the following analysis:

                1. Revenue Growth
                - Compare historical and forecast revenue growth.
                - Identify whether growth is accelerating or declining.
                - Explain the major trends.

                2. Profitability
                - Compare historical and forecast ROIC.
                - Compare ROIC against WACC.
                - Explain whether the company is creating economic value.

                3. Management Assessment
                - Compare the financial forecasts with management's
                    statements in Item 7.
                - Identify agreements and contradictions.
                - Cite the relevant management statements.
                - Do not invent management guidance.

                4. Valuation
                - Compare current market price with intrinsic value.
                - Evaluate upside/downside.
                - Assess whether the valuation provides a margin of safety.

                5. Investment Recommendation
                - Provide one recommendation: BUY, HOLD, SELL, or AVOID.
                - Explain the reasons.
                - Identify the biggest risks.
                - Explain what could change the recommendation.

                Use the supplied financial calculations as the source of truth.
                Do not invent financial figures.

                Return the following sections:

                Recommendation:
                Confidence:
                Financial Analysis:
                Management Assessment:
                Valuation Assessment:
                Key Risks:
                Investment Rationale:
                Conditions That Could Change the Recommendation:
                """
    k=RETRIEVAL_K
    fetch_k=MMR_FETCH_K
    lambda_mult=MMR_LAMBDA
    retriever = run_rag_pipeline(ticker, k, fetch_k, lambda_mult)
    if retriever:
        logger.info("---Retriever type::", type(retriever))
        result = analyze_stock(quest, financial_agent, retriever, model_name)
        return result["answer"]
    return "No Data available"

def update_tickers(sector):
    tickers = sector_tickers.get(sector, [])

    return gr.update(
        choices=tickers,
        value=[]
    )

def run_sensitivity_ui(
    ticker,
    sensitivity_data,
    wacc,
    terminal_growth,
    wacc_min,
    wacc_max,
    growth_min,
    growth_max,
    revenue_min,
    revenue_max,
    margin_min,
    margin_max,
):

    if not sensitivity_data:
        raise gr.Error("Please load a ticker first.")

    isdf = sensitivity_data["isdf"]
    bsdf = sensitivity_data["bsdf"]
    csdf = sensitivity_data["csdf"]

    cash = sensitivity_data["cash"]
    debt = sensitivity_data["debt"]
    shares = sensitivity_data["shares"]

    return run_sensitivity_analysis(
            ticker,
            isdf,
            bsdf,
            csdf,
            wacc,
            terminal_growth,
            cash,
            debt,
            shares,
            wacc_min,
            wacc_max,
            growth_min,
            growth_max,
            revenue_min,
            revenue_max,
            margin_min,
            margin_max,
        )

def load_tickers(values):
    """Load selected tickers and calculate ratios for the first ticker."""

    global tickers

    tickers = values

    if not tickers:
        return None, 0, "", pd.DataFrame()

    ticker = tickers[0]

    plot = create_charts(ticker)
    return plot, 0, ticker


def next_chart(index):
    """Move to the next ticker and calculate its ratios."""

    if not tickers:
        return (
            None,
            index,
            "",
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
        )
    

    index = min(index + 1, len(tickers) - 1)

    ticker = tickers[index]

    plot = create_charts(ticker)
    ratio_data, valuation_data, idf, bdf, cdf, sensitivity_data = get_ratios(ticker)
    ai_notes = get_ai_opinion(ticker, model_name,ratio_data,valuation_data)
    return plot, index, ticker, ratio_data, valuation_data, idf, bdf, cdf, ai_notes, sensitivity_data


def prev_chart(index):
    """Move to the previous ticker and calculate its ratios."""
    if not tickers:
        return (
            None,
            index,
            "",
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
        )
    

    index = max(index - 1, 0)

    ticker = tickers[index]

    plot = create_charts(ticker)
    ratio_data,valuation_data, idf, bdf, cdf, sensitivity_data = get_ratios(ticker)
    ai_notes = get_ai_opinion(ticker, model_name,ratio_data,valuation_data)
    return plot, index, ticker, ratio_data, valuation_data, idf, bdf, cdf, ai_notes, sensitivity_data


with gr.Blocks(title="Stock Dashboard") as demo:

    gr.Markdown(
        """
        # 📈 Stock Analysis Dashboard
        Select one or more stocks on the left, then use the tabs to explore
        **Technical Charts**, **Financial Statements**, **Financial Ratios**, and **Valuation**.
        """
    )

    # Keep application state local to the interface
    selected_tickers = gr.State([])
    state = gr.State(0)
    sensitivity_state = gr.State(None)

    with gr.Row(equal_height=False):

        # ============================================================
        # LEFT: Inputs / Controls
        # ============================================================
        with gr.Column(scale=1, min_width=260):

            gr.Markdown("### 🔎 Stock Selection")

            sector_dropdown = gr.Dropdown(
                choices=list(sector_tickers.keys()),
                label="Select Sector",
                value=None,
                interactive=True
            )

            ticker_dropdown = gr.Dropdown(
                choices=[],
                multiselect=True,
                label="Select Tickers",
                info="Select one or more SEC tickers"
            )

            sector_dropdown.change(
                fn=update_tickers,
                inputs=sector_dropdown,
                outputs=ticker_dropdown
            )

            load = gr.Button(
                "Load Stock",
                variant="primary"
            )

            current = gr.Textbox(
                label="Current Ticker",
                interactive=False
            )

            gr.Markdown("### Navigation")

            with gr.Row():
                prev = gr.Button("◀ Previous")
                next = gr.Button("Next ▶")

            gr.Markdown(
                """
                **Tip:** Select multiple tickers to compare them one at a
                time using the Previous/Next buttons.
                """
            )

        # ============================================================
        # RIGHT: Analysis Tabs
        # ============================================================
        with gr.Column(scale=5), gr.Tabs():

            # ----------------------------------------------------
            # Charts
            # ----------------------------------------------------
            with gr.Tab("📈 Charts"):

                gr.Markdown(
                    "### Technical Analysis"
                )

                plot = gr.Plot(
                    label="Technical Charts"
                )

            # ----------------------------------------------------
            # Financial Statements
            # ----------------------------------------------------
            with gr.Tab("📊 Financial Statements"):

                gr.Markdown(
                    "### Financial Statements Analysis"
                )

                idf = gr.Dataframe(
                    headers=None,
                    label="Income Statements",
                    interactive=False,
                    wrap=True
                )

                bdf = gr.Dataframe(
                    headers=None,
                    label="Balance Sheet",
                    interactive=False,
                    wrap=True
                )

                cdf = gr.Dataframe(
                    headers=None,
                    label="Cash Flow",
                    interactive=False,
                    wrap=True
                )

            # ----------------------------------------------------
            # Financial Ratios
            # ----------------------------------------------------
            with gr.Tab("📊 Financial Ratios"):

                gr.Markdown(
                    "### Financial Ratio Analysis"
                )

                ratios = gr.Dataframe(
                    headers=None,
                    label="Financial Ratios",
                    interactive=False,
                    wrap=True
                )

            # ----------------------------------------------------
            # Valuation
            # ----------------------------------------------------
            with gr.Tab("💰 Valuation"):

                gr.Markdown(
                    "### DCF & Valuation Analysis"
                )

                valuation = gr.Dataframe(
                    headers=None,
                    label="Valuation Analysis",
                    interactive=False,
                    wrap=True
                )

            # ----------------------------------------------------
            # Valuation
            # ----------------------------------------------------
            with gr.Tab("💰 AI Notes"):

                gr.Markdown(
                    "### AI Analysis"
                )

                ai_notes = gr.Markdown(label="AI Analysis")
            #-----------------------------------------------------
            # Sensitivity Analysis
            #-----------------------------------------------------
            
            with gr.Tab("Sensitivity Analysis"):

                gr.Markdown(
                    "## Enterprise Value Sensitivity Analysis"
                )

                gr.Markdown(
                    "Evaluate valuation under different financial assumptions."
                )

                # Assumption inputs
                with gr.Row():

                    wacc_input = gr.Number(
                        label="Base WACC",
                        value=0.08
                    )

                    terminal_growth_input = gr.Number(
                        label="Base Terminal Growth",
                        value=0.03
                    )

                with gr.Accordion(
                    "Sensitivity Ranges",
                    open=True
                ):

                    with gr.Row():

                        wacc_min_input = gr.Number(
                            label="Minimum WACC",
                            value=0.06
                        )

                        wacc_max_input = gr.Number(
                            label="Maximum WACC",
                            value=0.12
                        )

                        growth_min_input = gr.Number(
                            label="Minimum Terminal Growth",
                            value=0.01
                        )

                        growth_max_input = gr.Number(
                            label="Maximum Terminal Growth",
                            value=0.05
                        )

                    with gr.Row():

                        revenue_min_input = gr.Number(
                            label="Minimum Revenue Growth",
                            value=0.02
                        )

                        revenue_max_input = gr.Number(
                            label="Maximum Revenue Growth",
                            value=0.12
                        )

                        margin_min_input = gr.Number(
                            label="Minimum Operating Margin",
                            value=0.10
                        )

                        margin_max_input = gr.Number(
                            label="Maximum Operating Margin",
                            value=0.30
                        )

                run_sensitivity_btn = gr.Button(
                    "Run Sensitivity Analysis",
                    variant="primary"
                )

                # WACC vs Growth
                gr.Markdown("### 1. WACC vs Terminal Growth")

                ev_wacc_plot = gr.Plot(
                    label="Enterprise Value"
                )

                price_wacc_plot = gr.Plot(
                    label="Intrinsic Value Per Share"
                )

                # Revenue Growth vs Margin
                gr.Markdown(
                    "### 2. Revenue Growth vs Operating Margin"
                )

                ev_growth_plot = gr.Plot(
                    label="Enterprise Value"
                )

                price_growth_plot = gr.Plot(
                    label="Intrinsic Value Per Share"
                )
                run_sensitivity_btn.click(
                    fn=run_sensitivity_ui,
                    inputs=[
                        current,
                        sensitivity_state,
                        wacc_input,
                        terminal_growth_input,
                        wacc_min_input,
                        wacc_max_input,
                        growth_min_input,
                        growth_max_input,
                        revenue_min_input,
                        revenue_max_input,
                        margin_min_input,
                        margin_max_input,
                    ],
                    outputs=[
                        ev_wacc_plot,
                        price_wacc_plot,
                        ev_growth_plot,
                        price_growth_plot,
                    ],
                )

    # ================================================================
    # Load first ticker
    # ================================================================
    def load_tickers_ui(values):
        global tickers

        tickers = values or []

        if not tickers:
            return None, 0, "", [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, None

        ticker = tickers[0]
        plot = create_charts(ticker)
        ratio_data, valuation_data, idf, bdf, cdf, sensitivity_data = get_ratios(ticker)
        logger.info("df1 type:", type(idf))
        logger.info("df1 columns:", idf.columns.tolist())
        logger.info(idf.head())

        logger.info("df2 type:", type(bdf))
        logger.info("df2 columns:", bdf.columns.tolist())
        logger.info(bdf.head())
        ai_notes = get_ai_opinion(ticker, model_name,ratio_data,valuation_data)

        return (
            plot,
            0,
            ticker,
            tickers,
            ratio_data,
            valuation_data,
            idf,
            bdf,
            cdf,
            ai_notes,
            sensitivity_data,
        )

    load.click(
        fn=load_tickers_ui,
        inputs=ticker_dropdown,
        outputs=[
            plot,
            state,
            current,
            selected_tickers,
            ratios,
            valuation,
            idf,
            bdf,
            cdf,
            ai_notes,
            sensitivity_state,
        ]
    )

    # ================================================================
    # Next ticker
    # ================================================================
    next.click(
        fn=next_chart,
        inputs=state,
        outputs=[
            plot,
            state,
            current,
            ratios,
            valuation,
            idf,
            bdf,
            cdf,
            ai_notes,
            sensitivity_state,
        ]
    )

    # ================================================================
    # Previous ticker
    # ================================================================
    prev.click(
        fn=prev_chart,
        inputs=state,
        outputs=[
            plot,
            state,
            current,
            ratios,
            valuation,
            idf,
            bdf,
            cdf,
            ai_notes,
            sensitivity_state,
        ]
    )


demo.launch()
