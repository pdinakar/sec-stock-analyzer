import pandas as pd

FACT_CONCEPT_MAP = {

    "Cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash and Cash Equivalents",
        "Cash"
    ],

    "Inventory": [
        "InventoryNet",
        "InventoryLIFOReservePeriodCharge",
        "AirlineRelatedInventoryNet",
        "InventoryGross",
        "Inventory",
        "FIFOInventoryAmount",
    ],

    "AccountsPayable": [
        "AccountsPayableCurrent",
        "AccountsPayableTradeCurrent",
        "IncreaseDecreaseInAccountsPayable",
        "Accounts Payable",
        "AccountsPayable"
    ],

    "AccountsReceivable":[
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsAndOtherReceivablesNetCurrent",
        "AccountsReceivable",
        "IncreaseDecreaseInReceivables"
    ],

    "Assets": [
        "Total Assets",
        "Assets"
    ],

    "Liabilities": [
        "Total Liabilities",
        "Liabilities",
        "LiabilitiesNoncurrent"
    ],

    "LiabilitiesandEquity": [
        "LiabilitiesAndStockholdersEquity",
    ],

    "LongTermDebt":[
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtNoncurrent"
    ],

    "CapitalExpenditures":[
        #"CapitalExpendituresIncurredButNotYetPaid",
        "PaymentsToAcquirePropertyPlantAndEquipment"
    ],

    "StockholdersEquity": [
        "Stockholders Equity",
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],

    "PropertyPlantEquipment": [
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PropertyPlantAndEquipmentNet",
        "PropertyPlantEquipment"
    ],

    "CurrentAssets":[
        "AssetsCurrent",
        "CurrentAssets",
    ],

    "CurrentLiabilities":[
        "LiabilitiesCurrent",
        "CurrentLiabilities",
    ],

    "Sales": [
        "Revenues",
        "Revenue",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RegulatedAndUnregulatedOperatingRevenue",
        "RegulatedOperatingRevenue",
        "UnregulatedOperatingRevenue",
        "Sales"
    ],

    "COGS":[
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "COGS",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        "OtherCostOfOperatingRevenue"
    ],

    "GrossProfit":[
        "GrossProfit",
    ],

    "SGA":[
        "SellingGeneralAndAdministrativeExpense",
        "SellingAndMarketingExpense",
        "GeneralAndAdministrativeExpense",
    ],

    "Depreciation":[
        "Depreciation",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationDepletionAndAmortization",
        "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
        "RealEstateAccumulatedDepreciation",
    ],

    "OperatingIncome":[
        "OperatingIncomeLoss",
        "OperatingIncome"
    ],

    "DeferredTaxes":[
        "DeferredIncomeTaxesAndTaxCredits",
    ],

    "InterestExpense":[
        "InterestExpense",
        "InterestPaidNet",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ],

    "Reductionsoflongtermdebt": [
        "RepaymentsOfLongTermDebt",
        "RepaymentsOfLongTermDebtAndCapitalSecurities"
    ],

    "NewLongTermBorrowing": [
        "ProceedsFromIssuanceOfLongTermDebt"
    ],

    "NetIncome": [
        "NetIncomeLoss",
        "Net Income",
        "NetIncome"
    ],

    "NetCashfromOperatingActivities":[
            "us-gaap_NetCashProvidedByUsedInOperatingActivities",
            "NetCashfromOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivities"
    ],
    
    "PaymentsforPPE":[
        "us-gaap_PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAccumulatedDepreciationAndAmortization",

    ],

    "InterestPaid":[
        "InterestPaidNet",
        "InterestPayableCurrent",
        "InterestExpenseDebt",
        "us-gaap_InterestPaidNet",
    ],
    
    "SharesOutstanding":[
        "us-gaap_WeightedAverageNumberOfSharesOutstandingBasic",
        "CommonStockSharesOutstanding"
    ],

    "WeightedAverageDilutedSharesOutstanding":[
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],

    "DividendsPaid":[
            "PaymentsOfDividends",
            "PaymentsOfDividendsCommonStock",
            "DividendsCash",
            "DividendsPayableCurrent"
    ],

    "NetCashfromInvestingActivities": [
        "NetCashProvidedByUsedInInvestingActivities"
    ],

    "NetCashfromFinancingActivities": [
        "NetCashProvidedByUsedInFinancingActivities"
    ],

    "IncomeTax":[
        "us-gaap_IncomeTaxExpenseBenefit",
        "IncomeTaxesPaidNet"
    ],
    
}

def facts_df_normalize(df):

    # Create reverse mapping
    mapping = {value: key for key, values in FACT_CONCEPT_MAP.items() for value in values}

    #print(mapping)

    # Replace throughout the DataFrame
    df = df.replace(mapping)
    return df

def get_financial_periods(df):
    """Return only rows representing financial reporting periods."""
    
    dates = pd.to_datetime(
        df.index.astype(str).str.extract(r'^(\d{4}-\d{2}-\d{2})')[0],
        errors='coerce'
    )
    
    return df.loc[dates.notna().to_numpy()].copy()

def get_period_data(df):
    return df.loc[
        df.index.astype(str).str.contains(
            r'\(FY\)|\(Q[1-4]\)',
            regex=True,
            na=False
        )
    ].copy()

def normalize_year_columns(df):
    df = df.copy()

    df.columns = [
        str(col).split()[0]
        for col in df.columns
    ]

    return df

def make_year_columns(df):

    #df = df.copy()

    df["year"] = pd.to_datetime(df["end"]).dt.year

    # Keep annual observations
    df = df[df["form"] == "10-K"]

    # Remove duplicate concept/year observations
    df = df.drop_duplicates(
        subset=["concept", "year"],
        keep="last"
    )

    result = df.pivot(
        index="concept",
        columns="year",
        values="value"
    )

    return result.sort_index(axis=1)