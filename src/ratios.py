import asyncio

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from utils.logging import logger

from src.build_financial_statements import (
    BALANCE_SHEET_CONCEPTS,
    CASH_FLOW_CONCEPTS,
    INCOME_STATEMENT_CONCEPTS,
    build_financial_statement,
)
from src.facts_xbrl_parser import FACT_CONCEPT_MAP

from .facts_xbrl_parser import facts_df_normalize
from .financial_model import (
    forecast_balancesheet_stmt,
    forecast_cashflow_stmt,
    forecast_income_stmt,
)
from .sec_client import facts_download_from_sec
from .valuation import calculate_dcf, calculate_fcff

load_dotenv()

model_name = "gpt-4o"

RETRIEVAL_K = 4
MMR_FETCH_K = 20
MMR_LAMBDA = 0.5

# Columns group and sum
def categorize_col(name):
    if 'us-gaap_Revenue' in name:
        return 'Sales'
    elif 'us-gaap_CostOfGoods' in name:
        return 'COGS'
    else:
        return 'Other'

def sum_grouped_concept(tdf):
    tdf['Group_Key'] = tdf['concept'].apply(categorize_col)
    # Select columns to be summed, excluding the column you want to ignore
    excluded_column = 'concept'
    columns_to_sum = [col for col in tdf.select_dtypes(include=np.number).columns if col != excluded_column]
    summed_df = tdf.groupby('Group_Key')[columns_to_sum].sum().reset_index()
    return summed_df

# Liquidity Ratio
def get_curr_ratio(bs, df):

    df['curr_ratio'] = (
        bs.data.loc['CurrentAssets'] /
        bs.data.loc['CurrentLiabilities']
    )
    return df

def get_quick_ratio(bs,df):
    df['quick_ratio'] = (
            (bs.data.loc['CurrentAssets'] - bs.data.loc['Inventory'])/
            bs.data.loc['CurrentLiabilities']
        )
    return df

def old_get_cf_liquidity_ratio(bs,cs,df):
    logger.info("--liq_ratio::", bs.data.loc['Cash'], "::", cs.data.loc['NetCashfromOperatingActivities'],"::",bs.data.loc['Liabilities'])
    df['cf_liquidity_ratio'] = (
        (bs.data.loc['Cash'] + cs.data.loc['NetCashfromOperatingActivities'])/
        bs.data.loc['Liabilities']
        )
    logger.info("---cf_liq::",df.loc['cf_liquidity_ratio'])
    return df

def get_cf_liquidity_ratio(bs, cs, df):
    cash = bs.data.loc['Cash']
    cfo = cs.data.loc['NetCashfromOperatingActivities']
    liabilities = bs.data.loc['Liabilities']

    ratio = (cash + cfo) / liabilities

    logger.info("Ratio:")
    logger.info(ratio)

    logger.info("DF columns:")
    logger.info(df.columns.tolist())

    for year in ratio.index:
        if year in df.columns:
            df.loc['cf_liquidity_ratio', year] = ratio.loc[year]

    return df

def avg_collection_period(bs, isdf, df):
    logger.info("---avg coll::",bs.data.loc['AccountsReceivable'],"::",isdf.data.loc['Sales'])
    df['collection_period'] = bs.data.loc['AccountsReceivable'] / (isdf.data.loc['Sales'] / 365)
    return df

def days_inventory_held(bs, isdf, df):
    df['days_inv_held'] = bs.data.loc['Inventory'] / (isdf.data.loc['COGS'] / 365)
    return df

def days_payable_outstanding(bs, isdf,df):
    df['days_payable_outstanding'] = bs.data.loc['AccountsPayable'] / (isdf.data.loc['COGS'] / 365)
    return df

def net_trade_cycle(df):
   df['Net_Trade_Cycle'] = df['collection_period'] + df['days_inv_held'] - df['days_payable_outstanding']
   return df

#
## Activity Ratio
#
def ar_turnover(bs, isdf, df):
    df['ar_turnover'] = isdf.data.loc['Sales'] / bs.data.loc['AccountsReceivable']
    return df
  
def inv_turnover(bs, isdf,df):
    df['inv_turnover'] = isdf.data.loc['COGS'] / bs.data.loc['Inventory']
    return df

def ap_turnover(bs, isdf, df):
    df['acc_payable_turnover'] = isdf.data.loc['COGS'] / bs.data.loc['AccountsPayable']
    return df

def fixed_assets_turnover(bs, isdf,df):
    df['fxd_asst_turnover'] = isdf.data.loc['Sales'] / bs.data.loc['PropertyPlantEquipment']
    return df

def total_asset_turnover(bs, isdf, df):
    df['total_asst_turnover'] = isdf.data.loc['Sales'] / bs.data.loc['Assets']
    return df

## Leverage Ratio
#
def lt_debt_tot_capitalization(bs, df):
    # TODO Check Liabilities is Long term debt or we have to subtract current liab
    df['lt_dbt_to_tot_cap'] = bs.data.loc['Liabilities'] / (bs.data.loc['Liabilities'] + bs.data.loc['StockholdersEquity'])
    return df

def debt_to_equity(bs, df):
    df['dbt_to_equity'] = (bs.data.loc['LiabilitiesandEquity'] - bs.data.loc['StockholdersEquity']) / bs.data.loc['StockholdersEquity']
    return df

def times_int_earned(cs, df):
    df['times_int_earned'] = cs.data.loc['NetCashfromOperatingActivities'] / cs.data.loc['InterestPaid']
    return df

def cash_int_cvg(cs,isdf, df):
    df['cash_int_cvg'] = (cs.data.loc['NetCashfromOperatingActivities'] + cs.data.loc['InterestPaid'] + isdf.data.loc['IncomeTax'])/ cs.data.loc['InterestPaid']
    return df

def cf_adequacy(cs, bs, df):
    logger.info("-----CF_AD::", cs.data.loc['Reductionsoflongtermdebt'])
    df['cf_adequacy'] =   cs.data.loc['NetCashfromOperatingActivities'] / (cs.data.loc['PaymentsforPPE'] + cs.data.loc['Reductionsoflongtermdebt'] + cs.data.loc['InterestPaid'])
    return df

#
## Profitability Ratio
#
def gross_profit_margin(isdf, df):
    df['gross_profit_margin'] = (isdf.data.loc['Sales'] - isdf.data.loc['COGS']) / isdf.data.loc['Sales']
    return df

def op_profit_margin(isdf, df):
    df['operating_profit_margin'] = isdf.data.loc['OperatingIncome'] / isdf.data.loc['Sales']
    return df

def net_profit_margin(isdf, df):
    df['net_profit_margin'] = isdf.data.loc['NetIncome'] / isdf.data.loc['Sales']
    return df

def cf_margin(cs, isdf, df):
    df['cfl_margin'] = cs.data.loc['NetCashfromOperatingActivities'] / isdf.data.loc['Sales']
    return df

def ret_on_total_assets(isdf, bs, df):
    df['roa'] = isdf.data.loc['NetIncome'] / bs.data.loc['Assets']
    return df

def ret_on_equity(isdf, bs, df):
    df['roe'] = isdf.data.loc['NetIncome'] / bs.data.loc['StockholdersEquity']
    return df

def cash_return_on_assets(cs, bs, df):
    df['cash_return_on_assets'] = cs.data.loc['NetCashfromOperatingActivities'] / bs.data.loc['Assets']
    return df

def adjusted_return_on_assets(isdf, bs, df, Taxrate=.40):
    df['adjusted_return_on_assets'] = (isdf.data.loc['NetIncome'] + isdf.data.loc['InterestExpense'] *(1- Taxrate)) / bs.data.loc['Assets']
    return df

def financial_lev_index(bs,df):
    #df['financial_lev_index'] = df['roe'] / df['adjusted_return_on_assets']
    df['financial_lev_index'] = bs.data.loc['Assets'] / bs.data.loc['StockholdersEquity']
    return df

#
## Return to Investor
#
def earnings_per_share(isdf, df):
    df['eps'] = isdf.data.loc['NetIncome'] / isdf.data.loc['SharesOutstanding']
    return df

def pe_ratio(stock_price, df):
    # TO DO the price is current but not on specific date
    df['pe_ratio'] = stock_price / df['eps']
    return df

def dividend_per_share(cs, isdf,df):
    df['dps'] = cs.data.loc['DividendsPaid'] / isdf.data.loc['SharesOutstanding']
    return df

def div_yield(df):
    df['div_yield'] = df['dps'] / df['eps']
    return df
#
# Dupont
#
def dupont(df):
    df['roi'] = df['net_profit_margin'] * df['total_asst_turnover']
    df['roe_calc'] = df['roi'] * df['financial_lev_index']
    return df

async def get_quotes(symbols):
    """Get real-time quotes for multiple symbols."""
    if isinstance(symbols, str):
        symbols = [symbols]
    tickers = yf.Tickers(' '.join(symbols))

    quotes = []
    for symbol in symbols:
        ticker = tickers.tickers[symbol]
        info = ticker.info
        logger.info(info)
        quotes.append({
            'symbol': symbol,
            'name': info.get('shortName'),
            'price': info.get('currentPrice') or info.get('regularMarketPrice'),
            'change': info.get('regularMarketChange'),
            'change_percent': info.get('regularMarketChangePercent'),
            'volume': info.get('volume'),
            'market_cap': info.get('marketCap'),
            'pe_ratio': info.get('trailingPE'),
            'beta': info.get('beta'),
            'sector': info.get('sector'),
            'sharesOutstanding': info.get('sharesOutstanding')
        })
    return quotes

def calculate_ratios(ticker, bs, isdf, cs):

    ratio_df = pd.DataFrame()
    quote = asyncio.run(get_quotes(ticker))
    logger.info("stock_price::", quote[0]['price'])
    ratio_df = get_curr_ratio(bs,ratio_df)
    ratio_df = get_quick_ratio(bs,ratio_df)
    ratio_df = get_cf_liquidity_ratio(bs,cs,ratio_df)
    ratio_df = days_inventory_held(bs,isdf,ratio_df)
    ratio_df = avg_collection_period(bs, isdf,ratio_df)
    ratio_df = days_payable_outstanding(bs,isdf,ratio_df)
    ratio_df = net_trade_cycle(ratio_df)
    #ratio_df = get_financial_periods(ratio_df)
    ratio_df = ar_turnover(bs, isdf, ratio_df)
    ratio_df = inv_turnover(bs,isdf,ratio_df)
    ratio_df = ap_turnover(bs,isdf,ratio_df)
    ratio_df = fixed_assets_turnover(bs,isdf,ratio_df)
    ratio_df = total_asset_turnover(bs,isdf,ratio_df)
    ratio_df = lt_debt_tot_capitalization(bs, ratio_df)
    ratio_df = debt_to_equity(bs, ratio_df)
    ratio_df = times_int_earned(cs, ratio_df)
    ratio_df = cash_int_cvg(cs,isdf, ratio_df)
    ratio_df = cf_adequacy(cs, bs, ratio_df)
    ratio_df = gross_profit_margin(isdf, ratio_df)
    ratio_df = op_profit_margin(isdf, ratio_df)
    ratio_df = net_profit_margin(isdf, ratio_df)
    ratio_df = cf_margin(cs, isdf, ratio_df)
    ratio_df = ret_on_total_assets(isdf, bs, ratio_df)
    ratio_df = ret_on_equity(isdf,bs, ratio_df)
    ratio_df =  cash_return_on_assets(cs, bs, ratio_df)
    ratio_df =  adjusted_return_on_assets(isdf, bs, ratio_df)
    ratio_df = financial_lev_index(bs,ratio_df)
    ratio_df = earnings_per_share(isdf, ratio_df)
    ratio_df = dividend_per_share(cs, isdf,ratio_df)
    ratio_df = div_yield(ratio_df)
    ratio_df = dupont(ratio_df)
    ratio_df = pe_ratio(quote[0]['price'], ratio_df)
    logger.info("----Ratiopy----::",ratio_df)
    return ratio_df

def valuate_enterprise(market_cap, shares_outstanding, current_price, bs, isdf, cs):
    isf_df, _avg_int_rate = forecast_income_stmt(isdf, bs, cs)
    bsf_df=forecast_balancesheet_stmt(bs, isdf, isf_df)
    forecast_cashflow_stmt(bs, isdf, cs, isf_df, bsf_df)
    f_df = calculate_fcff(isf_df, bsf_df)
    logger.info("-----FCFF::", f_df)
    debt =  bs.data.loc["LongTermDebt"].iloc[-1]
    logger.info("Debt::", debt,"::", shares_outstanding)
    total_capital = market_cap + debt
    logger.info("--TC::", total_capital," ::", market_cap," SO::", shares_outstanding)
    equity_weight = market_cap / total_capital
    debt_weight = debt / total_capital
    cost_of_equity = (risk_free_rate + beta * (sp_market_rate-risk_free_rate))
    logger.info("CE::", cost_of_equity)
    avg_debt = (bs.data.loc["LongTermDebt"].iloc[-2] + bs.data.loc["LongTermDebt"].iloc[-1]) / 2
    cost_of_debt = abs(isdf.data.loc["InterestExpense"].iloc[-1] / avg_debt)
    wacc = (equity_weight * cost_of_equity  + debt_weight * cost_of_debt * (1 - tax_rate))
    logger.info("WACC::",wacc,"equity_weight::",equity_weight," debt weight::", debt_weight)
    dcf = calculate_dcf(f_df, wacc, terminal_growth)
    terminal_fcff = dcf["FCFF"].iloc[-1] * (1 + terminal_growth)
    terminal_value = ( terminal_fcff / (wacc - terminal_growth))
    terminal_pv = ( terminal_value * dcf["DiscountFactor"].iloc[-1])
    enterprise_value = ( dcf["PV_FCFF"].sum() + terminal_pv)
    logger.info("------Enterprise value::", enterprise_value,"::", shares_outstanding)
    intrinsic_value_per_share = enterprise_value / shares_outstanding 
    logger.info("---Share value::", intrinsic_value_per_share)

    # -----------------------------
    # Upside / Downside
    # -----------------------------

    if current_price and intrinsic_value_per_share:

        upside = (
            intrinsic_value_per_share / current_price
        ) - 1

    else:
        upside = np.nan
    
    valuation = pd.DataFrame({
        "Metric": [
            "Current Price",
            "Market Cap",
            "Free Cash Flow",
            "WACC",
            #"Growth Rate",
            #"Terminal Growth",
            "Enterprise Value",
            #"Equity Value",
            "Intrinsic Value / Share",
            "Upside / Downside",
            #"ROIC",
            #"ROIC - WACC"
        ],

        "Value": [
            current_price,
            market_cap,
            #fcf,
            terminal_fcff,
            wacc,
            #growth_rate,
            #terminal_growth_rate,
            enterprise_value,
            #equity_value,
            intrinsic_value_per_share,
            upside,
            #roic,
            #roic_spread
        ]
    })

    return valuation

def read_from_file(file_name):
    if 'is.xlsx' in file_name:
        is_df = pd.read_excel(file_name)
        return is_df
    elif 'cs.xlsx' in file_name:
        cs_df = pd.read_excel(file_name)
        return cs_df
    else:
        bs_df = pd.read_excel(file_name)
        return bs_df

if __name__ == "__main__":
    ticker_list = ["COST",]
    facts=False
    quote = asyncio.run(get_quotes(ticker_list))
    logger.info("beta::",quote[0]['beta'], " stock_price::", quote[0]['price'], " sector::", quote[0]['sector'])
    liq_df = pd.DataFrame()
    act_df = pd.DataFrame()
    lev_df = pd.DataFrame()
    prof_df = pd.DataFrame()
    investor_df = pd.DataFrame()
    beta = quote[0]['beta']
    price = quote[0]['price']
    shares_outstanding = quote[0]['sharesOutstanding']
    #market_cap = market_cap if market_cap is not None else price * shares_outstanding
    risk_free_rate=.041
    sp_market_rate = 0.082
    tax_rate=0.21
    terminal_growth= 0.042
    #logger.info("Market cap::", market_cap)
    try:
        for ticker in ticker_list:
            stmts = facts_download_from_sec(ticker)

            logger.info("---Bal Sheet-----------")
            logger.info(stmts["balance_sheet"].head(5))
            logger.info("---CF stmt-----------------")
            logger.info(stmts["cash_flow"].head(5))
            
            bs_df = facts_df_normalize(stmts['balance_sheet'])
            is_df = facts_df_normalize(stmts['income_statement'])
            cs_df = facts_df_normalize(stmts['cash_flow'])
            
            all_facts = pd.concat(
                [
                    stmts["balance_sheet"],
                    stmts["cash_flow"]
                ],
                ignore_index=True
            )
            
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
            
            logger.info("----Ratio-----")
            liq_df = get_curr_ratio(bs,liq_df)
            #logger.info("--curr ratio--::", liq_df)
            liq_df = get_quick_ratio(bs,liq_df)
            #logger.info("--q ratio--::", liq_df)
            liq_df = get_cf_liquidity_ratio(bs,cs,liq_df)
            #logger.info("--liq ratio--::", liq_df)
            liq_df = days_inventory_held(bs,isdf,liq_df)
            #logger.info("--inv--::", liq_df)
            liq_df = avg_collection_period(bs, isdf,liq_df)
            #logger.info("--coll--::", liq_df)
            liq_df = days_payable_outstanding(bs,isdf,liq_df)
            #logger.info("--pay--::", liq_df)
            liq_df = net_trade_cycle(liq_df)
            #logger.info("--------tc:-",liq_df)
            #liq_df = get_financial_periods(liq_df)
            logger.info(liq_df)
            act_df = ar_turnover(bs, isdf, act_df)
            #logger.info("---ar::", act_df)
            act_df = inv_turnover(bs,isdf,act_df)
            act_df = ap_turnover(bs,isdf,act_df)
            act_df = fixed_assets_turnover(bs,isdf,act_df)
            act_df = total_asset_turnover(bs,isdf,act_df)
            logger.info("-----act_df--------")
            logger.info(act_df)
            lev_df = lt_debt_tot_capitalization(bs, lev_df)
            lev_df = debt_to_equity(bs, lev_df)
            lev_df = times_int_earned(cs, lev_df)
            lev_df = cash_int_cvg(cs,isdf, lev_df)
            lev_df = cf_adequacy(cs, bs, lev_df)
            logger.info("------lev_df-------")
            #lev_df = get_financial_periods(lev_df)
            #logger.info(lev_df)
            prof_df = gross_profit_margin(isdf, prof_df)
            prof_df = op_profit_margin(isdf, prof_df)
            prof_df = net_profit_margin(isdf, prof_df)
            prof_df = cf_margin(cs, isdf, prof_df)
            prof_df = ret_on_total_assets(isdf, bs, prof_df)
            prof_df = ret_on_equity(isdf,bs, prof_df)
            prof_df =  cash_return_on_assets(cs, bs, prof_df)
            prof_df =  adjusted_return_on_assets(isdf, bs, prof_df)
            #prof_df = financial_lev_index(bs,prof_df)
            logger.info("-----prof_df--------")
            #prof_df = get_financial_periods(prof_df)
            #logger.info(prof_df)
            investor_df = earnings_per_share(isdf, investor_df)
            investor_df = dividend_per_share(cs, isdf,investor_df)
            investor_df = div_yield(investor_df)
            #investor_df = dupont(act_df, prof_df,investor_df)
            investor_df = pe_ratio(quote[0]['price'], investor_df)
            #investor_df = get_financial_periods(investor_df)
            logger.info("-----investor_df--------")
            logger.info(investor_df)
            #calculate_avg_revenue_growth(isdf)
            if shares_outstanding is None:
                shares_outstanding = isdf.data.loc['SharesOutstanding'].mean()
            market_cap =quote[0]['market_cap']
            if market_cap is None:
                market_cap = price * shares_outstanding
            valuate_enterprise(market_cap, shares_outstanding, price, bs, isdf, cs)
            logger.info("----------Starting Forecast-----------")
            isf_df, _avg_int_rate = forecast_income_stmt(isdf, bs, cs)
            logger.info("---Income forecast comp-----------:",isf_df.head(5))
            bsf_df=forecast_balancesheet_stmt(bs, isdf, isf_df)
            logger.info("---BS forecast comp-----------",bsf_df.head(5))
            cs_df = forecast_cashflow_stmt(bs, isdf, cs, isf_df, bsf_df)
            logger.info("---CF forecast comp-----------", cs_df.head(5))
            """
            financial_agent = create_financial_agent(model_name, isf_df, bsf_df, cs_df)
            result = financial_agent.invoke({
                                                "input": (
                                                    "Compare revenue growth and ROIC across "
                                                    "the historical and forecast periods."
                                                )
                                            })
            logger.info(result["output"])
            quest = "Compare revenue growth and ROIC across the historical and forecast periods. Check whether it matches with managements view in item7"
            k=RETRIEVAL_K
            fetch_k=MMR_FETCH_K
            lambda_mult=MMR_LAMBDA
            retriever = run_rag_pipeline(ticker, k, fetch_k, lambda_mult)
            logger.info("---Retriever type::", type(retriever))
            result = analyze_stock(quest, financial_agent, retriever, model_name)
            logger.info("AI response type----------->>",type(result))
            logger.info(result)
            """
            """
            isf_df, avg_int_rate = forecast_income_stmt(isdf, bs, cs)
            bsf_df=forecast_balancesheet_stmt(bs, isdf, isf_df)
            forecast_cashflow_stmt(bs, isdf, cs, isf_df, bsf_df)
            #calculate_wacc(bs, beta, market_cap, tax_rate)
            logger.info("Equity::", bs.data.loc["StockholdersEquity"].iloc[-1])
            f_df = calculate_fcff(isf_df, bsf_df)
            logger.info("-----FCFF::", f_df)
            debt =  bs.data.loc["LongTermDebt"].iloc[-1]
            logger.info("Debt::", debt,"::", shares_outstanding)
            total_capital = market_cap + debt
            logger.info("--TC::", total_capital," ::", market_cap," SO::", shares_outstanding)
            equity_weight = market_cap / total_capital
            debt_weight = debt / total_capital
            cost_of_equity = (risk_free_rate + beta * (sp_market_rate-risk_free_rate))
            logger.info("CE::", cost_of_equity)
            avg_debt = (bs.data.loc["LongTermDebt"].iloc[-2] + bs.data.loc["LongTermDebt"].iloc[-1]) / 2
            cost_of_debt = abs(isdf.data.loc["InterestExpense"].iloc[-1] / avg_debt)
            wacc = (equity_weight * cost_of_equity  + debt_weight * cost_of_debt * (1 - tax_rate))
            logger.info("WACC::",wacc,"equity_weight::",equity_weight," debt weight::", debt_weight)
            dcf = calculate_dcf(f_df, wacc, terminal_growth)
            terminal_fcff = dcf["FCFF"].iloc[-1] * (1 + terminal_growth)
            terminal_value = ( terminal_fcff / (wacc - terminal_growth))
            terminal_pv = ( terminal_value * dcf["DiscountFactor"].iloc[-1])
            enterprise_value = ( dcf["PV_FCFF"].sum() + terminal_pv)
            logger.info("------Enterprise value::", enterprise_value,"::", shares_outstanding)
            per_share_val = enterprise_value / shares_outstanding 
            logger.info("---Share value::", per_share_val)
            """
    except Exception as e:
        logger.info(f"Error processing {ticker}: {e}")
