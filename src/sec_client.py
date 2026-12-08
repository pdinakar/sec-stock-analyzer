import json
import os
import pandas as pd
import requests
from dotenv import load_dotenv
from edgar import Company, set_identity
from edgar.xbrl import XBRLS
from io import StringIO

#from src.facts_xbrl_parser import facts_df_normalize
from src.financial_model import forecast_income_stmt, forecast_balancesheet_stmt

from src.build_financial_statements import BALANCE_SHEET_CONCEPTS, INCOME_STATEMENT_CONCEPTS, CASH_FLOW_CONCEPTS, build_financial_statement,build_xbrl_financial_statement
from src.facts_xbrl_parser import FACT_CONCEPT_MAP
from utils.logging import logger

load_dotenv()
set_identity(os.getenv("EMAIL"))


def download_from_sec(ticker):
    # Find a company
    company = Company(ticker)  # Ticker Symbol

    # Get company filings
    #filings = company.get_filings() 

    # Filter by form 
    #insider_filings = filings.filter(form="4")  # Insider transactions

    # Get the latest filing
    #insider_filing = insider_filings[0]

    # Convert to a data object
    #ownership = insider_filing.obj()

    balance_sheet = company.get_financials().balance_sheet()
    income_stmt = company.get_financials().income_statement()
    cash_flow = company.get_financials().cashflow_statement()

    bsdf=balance_sheet.to_dataframe()
    isdf=income_stmt.to_dataframe()
    csdf=cash_flow.to_dataframe()
    return {
        "balance_sheet": bsdf,
        "income_statement": isdf,
        "cash_flow": csdf
    }

def get_mda_data(symbol):
    # 1. Look up the company ticker
    company = Company(symbol)

    # 2. Pull the absolute latest 10-K filing object
    latest_10k = company.get_filings(form="10-K").latest()

    # 3. Convert the raw text data into a typed TenK object mapping
    tenk_object = latest_10k.obj()

    # 5. Extract Item 7 (MD&A) as clean text strings directly!
    item_7_text = tenk_object.management_discussion

    logger.info("--- ITEM 7 PREVIEW ---")
    logger.info(item_7_text[:1000])  # logger.infos the first 1000 characters
    return item_7_text


def classify_concept(concept):

    balance_sheet_keywords = [
        "Assets",
        "Cash",
        "Receivable",
        "Inventory",
        "PropertyPlantAndEquipment",
        "PropertyPlantAndEquipmentNet",
        "Liabilities",
        "Debt",
        "Payable",
        "Equity",
        "StockholdersEquity"
    ]

    income_statement_keywords = [
        "Revenue",
        "Sales",
        "Depreciation",
        "COGS",
        "SGA",
        "SellingGeneralAndAdministrativeExpense",
        "GeneralAndAdministrativeExpense",
        "CostOfRevenue",
        "CostOfGoods",
        "GrossProfit",
        "OperatingIncome",
        "OperatingIncomeLoss",
        "OperatingExpenses",
        "TotalOperatingExpenses",
        "InterestExpense",
        "IncomeLoss",
        "NetIncome",
        "NetIncomeToCommonShareholders",
        "EarningsPerShare",
        "SharesOutstanding"
    ]

    cash_flow_keywords = [
        "CashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireBusinesses",
        "PaymentsOfDividends",
        "ProceedsFromIssuance",
        "RepaymentsOfDebt",
        "Reductionsoflongtermdebt",
        "DividendsPaid",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "InterestPaidNet",
        "CapitalExpendituresIncurredButNotYetPaid"
    ]

    if any(x in concept for x in balance_sheet_keywords):
        return "balance_sheet"

    if any(x in concept for x in cash_flow_keywords):
        return "cash_flow"

    if any(x in concept for x in income_statement_keywords):
        return "income_statement"

    return None

def facts_to_dataframe(facts):

    rows = []

    for concept, values in facts.items():

        for fact in values:

            rows.append({
                "concept": concept,
                "end": fact.get("end"),
                "start": fact.get("start"),
                "value": fact.get("val"),
                "form": fact.get("form"),
                "filed": fact.get("filed"),
                "fy": fact.get("fy"),
                "fp": fact.get("fp"),
                "accn": fact.get("accn")
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    df["end"] = pd.to_datetime(df["end"])

    return df.sort_values(
        ["end", "concept"]
    ).reset_index(drop=True)

def facts_download_from_sec(ticker, years=5):
    """
    Download approximately `years` of historical SEC XBRL facts
    and return standardized financial statement DataFrames.
    """

    # ---------------------------------------------------------
    # 1. Find company and CIK
    # ---------------------------------------------------------
    company = Company(ticker)
    cik = str(company.cik).zfill(10)

    logger.info(f"{ticker} -> CIK {cik}")

    # ---------------------------------------------------------
    # 2. Get SEC Company Facts
    # ---------------------------------------------------------
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

    headers = {
        "User-Agent": "pauldinakaran@gmail.com"
    }

    response = requests.get(url, headers=headers)
    response.raise_for_status()

    facts = response.json()

    data = facts["facts"]["us-gaap"]
    logger.info(data.keys())

    #with open(f"./data/{ticker}_companyfacts.json", "w", encoding="utf-8") as f:
    #    json.dump(response.json(), f, indent=2)
    # ---------------------------------------------------------
    # 3. Determine date range
    # ---------------------------------------------------------
    end_date = pd.Timestamp.today()
    start_date = end_date - pd.DateOffset(years=years)

    # ---------------------------------------------------------
    # 4. Extract US-GAAP facts
    # ---------------------------------------------------------
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    balance_sheet = {}
    income_statement = {}
    cash_flow = {}

    # ---------------------------------------------------------
    # 5. Process every XBRL concept
    # ---------------------------------------------------------
    for concept_name, concept_data in us_gaap.items():
        #logger.info("----Concept_name::", concept_name)
        logger.info(f"----Concept_name:::{ticker}_{concept_name}")
        units = concept_data.get("units", {})

        for values in units.values():

            for fact in values:

                end = fact.get("end")

                if not end:
                    continue

                end = pd.to_datetime(end)

                # Keep only last N years
                if end < start_date:
                    continue

                # Only use annual 10-K facts for now
                form = fact.get("form")
                logger.info("------Form::", form)
                if form != "10-K":
                    continue

                # -------------------------------------------------
                # Determine statement
                # -------------------------------------------------
                statement = classify_concept(concept_name)
                logger.info("--------Statement::", statement)
                if statement == "balance_sheet":
                    balance_sheet.setdefault(
                        concept_name, []
                    ).append(fact)

                elif statement == "income_statement":
                    income_statement.setdefault(
                        concept_name, []
                    ).append(fact)

                elif statement == "cash_flow":
                    cash_flow.setdefault(
                        concept_name, []
                    ).append(fact)

    # ---------------------------------------------------------
    # 6. Convert to DataFrames
    # ---------------------------------------------------------
    bsdf = facts_to_dataframe(balance_sheet)
    isdf = facts_to_dataframe(income_statement)
    csdf = facts_to_dataframe(cash_flow)

    return {
        "balance_sheet": bsdf,
        "income_statement": isdf,
        "cash_flow": csdf
    }

def edgar_get_facts(ticker):

    company = Company(ticker)

    # Get historical company facts
    facts = company.get_facts()

    # Historical income statement
    income = facts.income_statement()

    # Historical balance sheet
    balance = facts.balance_sheet()

    # Historical cash flow statement
    cashflow = facts.cash_flow_statement()

    # Convert to Pandas
    income_df = income.to_dataframe()
    balance_df = balance.to_dataframe()
    cashflow_df = cashflow.to_dataframe()

    print(income_df)
    print(balance_df)
    print(cashflow_df)

def edgar_xbrl_filings(ticker):

    company = Company(ticker)

    # Get five annual 10-K filings
    filings = company.get_filings(
        form="10-K",
        amendments=False
    ).head(5)

    # Combine XBRL data from the filings
    xbrls = XBRLS.from_filings(filings)

    # Extract statements
    statements = xbrls.statements

    income = statements.income_statement()
    balance = statements.balance_sheet()
    cashflow = statements.cash_flow_statement()

    # Convert to DataFrames
    income_df = income.to_dataframe()
    income_df['concept'] = income_df['concept'].str.replace('^us-gaap_', '', regex=True)
    balance_df = balance.to_dataframe()
    balance_df['concept'] = balance_df['concept'].str.replace('^us-gaap_', '', regex=True)
    cashflow_df = cashflow.to_dataframe()
    cashflow_df['concept'] = cashflow_df['concept'].str.replace('^us-gaap_', '', regex=True)

    print(income_df.columns)
    #print(balance_df.columns)
    #print(cashflow_df.columns)
    return income_df, balance_df, cashflow_df

def read_from_file(file_name):
    bs_df = pd.read_excel(file_name)
    logger.info(bs_df.iloc[:,[2,3,4]])

def get_sec_tickers():

    url = "https://www.sec.gov/files/company_tickers.json"

    headers = {
        "User-Agent": "pauldinakaran@gmail.com"
    }

    response = requests.get(url, headers=headers)
    response.raise_for_status()

    data = response.json()

    ticker_df = pd.DataFrame.from_dict(data, orient="index")
    logger.info(ticker_df.head(5))
    tickers = ticker_df["ticker"].dropna().tolist()
    logger.info(len(tickers))
    return tickers

def get_sp500_by_sector(sp500_df):

    # Group tickers by sector
    sector_groups = (
        sp500_df.groupby("sector")["ticker"]
        .apply(list)
        .to_dict()
    )
    return sector_groups

def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/140.0.0.0 Safari/537.36"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    sp500_df = pd.read_html(
        StringIO(response.text),
        header=0
    )[0]

    sp500_df = sp500_df.rename(columns={
        "Symbol": "ticker",
        "Security": "company",
        "GICS Sector": "sector",
        "GICS Sub-Industry": "industry"
    })

    sp500_df["ticker"] = (
        sp500_df["ticker"].str.replace(".", "-", regex=False)
    )

    logger.info(sp500_df[[
        "ticker", "company", "sector", "industry"
    ]].head(20))

    logger.info("Total records:", len(sp500_df))

    sp500_df.to_csv("sp500_tickers.csv", index=False)

    logger.info(sp500_df[[
        "ticker", "company", "sector", "industry"
    ]].to_string(index=False))

    logger.info("Total stocks:", len(sp500_df))

    sector_groups = get_sp500_by_sector(sp500_df)
    return sector_groups
    #return sp500_df[["ticker","sector"]].tolist()

if __name__ == "__main__":
    """
    sp_500 = get_sp500_tickers()
    logger.info("--------------------------------------")
    logger.info(sp_500.head(10))
    logger.info("--------------------------------------")
    """
    ticker_list = ["DIS"]
    fin_ret=1
    for ticker in ticker_list:

        if fin_ret == 1:
            is_df, bs_df, cs_df = edgar_xbrl_filings(ticker)
            all_facts = pd.concat(
                [
                    bs_df,
                    cs_df
                ],
                ignore_index=True
            )
            bs_statement = build_xbrl_financial_statement(
                            df=bs_df,
                            statement_type="balance_sheet",
                            required_concepts=BALANCE_SHEET_CONCEPTS,
                            concept_map=FACT_CONCEPT_MAP
            )
            print(bs_statement.data.columns)
            print(bs_statement.data)
            income_statement = build_xbrl_financial_statement(
                            df=is_df,
                            statement_type="income_statement",
                            required_concepts=INCOME_STATEMENT_CONCEPTS,
                            concept_map=FACT_CONCEPT_MAP
            )
            cf_statement = build_xbrl_financial_statement(
                            df=all_facts,
                            statement_type="cash_flow",
                            required_concepts=CASH_FLOW_CONCEPTS,
                            concept_map=FACT_CONCEPT_MAP
            )
            print(income_statement.data.columns)
            print(income_statement.data)
            isf_df, _avg_int_rate = forecast_income_stmt(income_statement, bs_statement, cf_statement)
            bsf_df=forecast_balancesheet_stmt(bs_statement, income_statement, isf_df)
            print(isf_df.columns.tolist())
            print(isf_df)
            print("------------------------------------------------")
            print(bsf_df.columns.tolist())
            print(bsf_df)
        else:
            stmts=facts_download_from_sec(ticker)
            logger.info("-------------",stmts['balance_sheet'].to_json())
            with open(f"./data/{ticker}_bs.json", "w", encoding="utf-8") as f:
                json.dump(stmts['balance_sheet'].to_json(), f, indent=2)
            with open(f"./data/{ticker}_is.json", "w", encoding="utf-8") as f:
                json.dump(stmts['income_statement'].to_json(), f, indent=2)
            with open(f"./data/{ticker}_cs.json", "w", encoding="utf-8") as f:
                json.dump(stmts['cash_flow'].to_json(), f, indent=2)
        # read_from_file(ticker+"cs.xlsx")
            bs_df = stmts['balance_sheet']
            is_df = stmts['income_statement']
            print(is_df.columns.tolist())
            print(is_df.head(1700).to_string())
            cs_df = stmts['cash_flow']
            #isdf = fact_build_incomestatement_sheet(is_df)
            # bs_statement = build_financial_statement(
            #                 facts_df=bs_df,
            #                 statement_type="balance_sheet",
            #                 required_concepts=BALANCE_SHEET_CONCEPTS,
            #                 concept_map=FACT_CONCEPT_MAP
            # )
            income_statement = build_financial_statement(
                            facts_df=is_df,
                            statement_type="income_statement",
                            required_concepts=INCOME_STATEMENT_CONCEPTS,
                            concept_map=FACT_CONCEPT_MAP
            )
            # cf_statement = build_financial_statement(
            #                 facts_df=cs_df,
            #                 statement_type="cash_flow",
            #                 required_concepts=CASH_FLOW_CONCEPTS,
            #                 concept_map=FACT_CONCEPT_MAP
            # )
            # logger.info("----------------------------------------------------")
            # logger.info(type(income_statement.data))
            # logger.info(income_statement.data.columns.tolist())
            # logger.info(income_statement.data.head().to_string())
            # logger.info("----------------------------------------------------")
            # logger.info(type(bs_statement.data))
            # logger.info(bs_statement.data.columns.tolist())
            # logger.info(bs_statement.data.head().to_string())
            print(income_statement.data.columns)
            print(income_statement.data)
            # logger.info(bs_statement.data.loc["PropertyPlantEquipment"])
            # isf_df, _avg_int_rate = forecast_income_stmt(income_statement, bs_statement, cf_statement)
            print(is_df.data.head().to_string())
            #facts_df_normalize(bsdf)
