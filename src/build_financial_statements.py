from dataclasses import dataclass
import pandas as pd

@dataclass
class FinStmt:
    data: pd.DataFrame

@dataclass
class BalanceSheet:
    data: pd.DataFrame

@dataclass

class IncomeStatement:
    data: pd.DataFrame

@dataclass

class CashFlow:
    data: pd.DataFrame

BALANCE_SHEET_CONCEPTS = [
        "Assets",
        "CurrentAssets",
        "CurrentLiabilities",
        "Inventory",
        "Cash",
        "StockholdersEquity",
        "Liabilities",
        "LongTermDebt",
        "AccountsReceivable",
        "AccountsPayable",
        "LiabilitiesandEquity",
        "PropertyPlantEquipment",
        "LongTermDebtCurrent",
        "LongTermDebtNoncurrent",
        "ShortTermBorrowings",
    ]

INCOME_STATEMENT_CONCEPTS = [
        'Sales',
        'COGS',
        'SGA',
        'Depreciation',
        'OperatingIncome',
        'InterestExpense',
        'NetIncome',
        'IncomeTax',
        'SharesOutstanding',
        "ResearchAndDevelopment",
        "GrossProfit",
        "IncomeBeforeTax",
        "WeightedAverageDilutedSharesOutstanding",
    ]

CASH_FLOW_CONCEPTS = [

         # Operating Activities
        "NetCashfromOperatingActivities",
        "Depreciation",
        "ShareBasedCompensation",
        "InterestPaid",

        # Working Capital Changes
        "ChangeInAccountsReceivable",
        "ChangeInInventory",
        "ChangeInAccountsPayable",
        "ChangeInOtherWorkingCapital",

        # Investing Activities
        "PaymentsforPPE",
        "CapitalExpenditures",

        # Financing Activities
        "NewLongTermBorrowing",
        "Reductionsoflongtermdebt",
        "DividendsPaid",
        "PaymentsForRepurchaseOfCommonStock",

        # Cash Reconciliation
        "NetCashfromInvestingActivities",
        "NetCashfromFinancingActivities",
        "ChangeInCash",
    ]

def normalize_concept(concept):
    """Allow concepts with or without the us-gaap_ prefix."""
    return str(concept).replace("us-gaap_", "")

def build_xbrl_financial_statement(
    facts_df,
    statement_type,
    required_concepts,
    concept_map,
    num_years=5):

    df = facts_df.copy()
    # 1. Drop unwanted columns
    df = df.drop(
        columns=["preferred_sign", "label", "standard_concept"]
    )

    # 2. Rename date columns to year only
    df = df.rename(
        columns={
            col: col[:4]
            for col in df.columns
            if col != "concept"
        }
    )

    # 3. Sort year columns in descending order
    years = sorted(
        [col for col in df.columns if col != "concept"],
        reverse=False
    )

    # 4. Reorder columns
    df = df[["concept"] + years]

        # Build output
    print("--Required Concepts-------")
    print(required_concepts)
    result = pd.DataFrame(
        index=required_concepts,
        columns=years,
        dtype="float64"
    )

    # Reverse mapping: XBRL concept -> required concept
    reverse_mapping = {
        xbrl_concept: required_concept
        for required_concept, xbrl_concepts in concept_map.items()
        for xbrl_concept in xbrl_concepts
    }
    # Keep only matching rows
    df = df[df["concept"].isin(reverse_mapping)].copy()
    # Rename matching concepts
    df["concept"] = df["concept"].map(reverse_mapping)
    # Replace matching concepts, retaining all rows
    #df["concept"] = df["concept"].replace(reverse_mapping)
    print(df.columns)
    print(df.head(20).to_string())
    df = df.set_index("concept")
    # Ensure all required concepts are present
    df = df[~df.index.duplicated(keep='first')].reindex(required_concepts)
    #df = df[~df.index.duplicated(keep='first')].reindex(concept_map.keys())
    #df = df.reindex(concept_map.keys())
    #df = df.reset_index(drop=True)
    print("-------XBRL_CONC::",df.columns)
    return FinStmt(data=df)

def build_financial_statement(
    facts_df,
    statement_type,
    required_concepts,
    concept_map,
    num_years=5
):
    df = facts_df.copy()

    if "concept" not in df.columns:
        df = df.reset_index()

    required_columns = ["concept", "end", "value", "filed"]
    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")

    if "start" in df.columns:
        df["start"] = pd.to_datetime(df["start"], errors="coerce")

    df["normalized_concept"] = df["concept"].apply(normalize_concept)

    # Select instant or duration facts
    if statement_type == "balance_sheet":
        df = df[df["start"].isna()].copy()

    elif statement_type in ["income_statement", "cash_flow"]:
        df = df[df["start"].notna()].copy()

        df["duration_days"] = (
            df["end"] - df["start"]
        ).dt.days

        # Annual facts
        df = df[df["duration_days"].between(300, 380)].copy()

    else:
        raise ValueError(f"Unknown statement type: {statement_type}")

    # Prefer annual 10-K facts
    if "form" in df.columns:
        df = df[df["form"] == "10-K"]

    if "fp" in df.columns:
        df = df[df["fp"] == "FY"]

    df["year"] = df["end"].dt.year

    years = sorted(df["year"].dropna().unique())[-num_years:]
    df = df[df["year"].isin(years)].copy()

    # Build output
    print("--Required Concepts-------")
    print(required_concepts)
    result = pd.DataFrame(
        index=required_concepts,
        columns=years,
        dtype="float64"
    )

    for output_concept in required_concepts:

        candidates = concept_map.get(output_concept, [])

        for candidate in candidates:

            candidate = normalize_concept(candidate)

            matching = df[
                df["normalized_concept"] == candidate
            ].copy()

            if matching.empty:
                continue

            # Latest filed fact for each reporting year
            matching = matching.sort_values("filed")

            matching = matching.drop_duplicates(
                subset=["year"],
                keep="last"
            )

            for _, row in matching.iterrows():
                result.loc[output_concept, row["year"]] = row["value"]

            # Use the first available candidate in the map
            break

    result = result.apply(pd.to_numeric, errors="coerce")
    print("Statement::")
    print("Result::", result.columns.tolist())
    print(result.head(20).to_string())
    return FinStmt(data=result)