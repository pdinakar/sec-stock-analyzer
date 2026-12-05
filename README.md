# SEC Stock Analyzer – AI-Powered Financial Analysis & Valuation

An AI-powered stock analysis application that combines **SEC EDGAR financial data, Python-based financial modeling, Discounted Cash Flow (DCF) valuation, and Retrieval-Augmented Generation (RAG)** to help investors analyze publicly traded companies.

The application retrieves financial information from SEC filings, builds historical and forecasted financial statements, calculates key financial ratios, estimates intrinsic stock value, and uses AI to analyze company disclosures and management commentary.

## Key Features

### 1. SEC EDGAR Financial Data Extraction
- Retrieve company financial information from SEC EDGAR.
- Extract historical income statements, balance sheets, and cash flow statements.
- Retrieve company Management's Discussion and Analysis (MD&A) from 10-K filings.
- Map SEC XBRL concepts to standardized financial statement line items.
- Handle missing financial concepts and variations in company reporting.

### 2. Financial Statement Analysis
- Analyze historical financial performance.
- Calculate revenue growth and operating margins.
- Analyze profitability, liquidity, leverage, and efficiency ratios.
- Evaluate Return on Invested Capital (ROIC).
- Examine cash flow trends and capital expenditure patterns.

### 3. Financial Forecasting
Build projected financial statements using historical company performance and financial assumptions.

Forecasting includes:
- Revenue growth
- Operating expenses
- Depreciation and amortization
- Capital expenditures (CapEx)
- Net working capital
- Free Cash Flow to Firm (FCFF)

### 4. DCF Valuation
Estimate company intrinsic value using a Discounted Cash Flow model.

Key valuation components:
- Weighted Average Cost of Capital (WACC)
- Forecast Free Cash Flow to Firm (FCFF)
- Terminal value
- Terminal growth rate
- Enterprise value
- Equity value
- Intrinsic value per share
- Upside/downside potential relative to market price

### 5. AI-Powered SEC Filing Analysis (RAG)
Use Retrieval-Augmented Generation to analyze company disclosures and management commentary.

Technology:
- Document loading and processing using Docling.
- Recursive text splitting.
- Vector embeddings using BGE Small.
- Vector storage and retrieval using Chroma.
- Large Language Model integration using Llama 3.1.
- Retrieval evaluation using RAGAS.

AI analysis focuses on:
- Management commentary and business performance.
- Revenue and profitability trends.
- Business risks and challenges.
- Competitive and operational developments.
- Financial outlook and management expectations.

### 6. Stock Screening and Visualization
- Browse S&P 500 companies by sector.
- Screen stocks based on financial metrics.
- Compare market price with estimated intrinsic value.
- Visualize financial performance and valuation metrics.
- Generate AI-assisted investment analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Financial Data | SEC EDGAR, XBRL, yfinance |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Application UI | Gradio |
| AI / LLM | LangChain, Llama 3.1 |
| RAG | Docling, Chroma |
| Embeddings | BGE Small |
| Evaluation | RAGAS |
| Database / Vector Store | Chroma |

## Project Structure

```text
edgar_proj/
│
├── dashboard/
│   └── app.py
│
├── src/
│   ├── sec_client.py
│   ├── build_financial_statements.py
│   └── financial_model.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Additional modules and data directories may be added as the project evolves.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/sec-stock-analyzer.git

cd sec-stock-analyzer
```

### 2. Create a Python virtual environment

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Example:

```env
SEC_USER_AGENT=Your Name your-email@example.com
HF_TOKEN=your_huggingface_token
```

Add other required application credentials as needed.

**Important:** Never commit your `.env` file or API credentials to GitHub.

### 5. Run the application

```bash
python dashboard/app.py
```

The Gradio application will provide a local web interface.

## Financial Modeling Methodology

The application uses Free Cash Flow to Firm (FCFF) for DCF valuation.

**Free Cash Flow to Firm:**

```text
FCFF = NOPAT
     + Depreciation & Amortization
     - Capital Expenditures
     - Change in Net Working Capital
```

**Discounted Cash Flow:**

```text
Enterprise Value =
Present Value of Forecast FCFF
+ Present Value of Terminal Value
```

Terminal value is estimated using the Gordon Growth Model:

```text
Terminal Value =
FCFF(n+1) / (WACC - Terminal Growth Rate)
```

The enterprise value is subsequently adjusted for net debt and other relevant claims to estimate equity value and intrinsic value per share.

## Data Sources

- **SEC EDGAR:** Historical financial statements, company filings, XBRL data, and 10-K MD&A disclosures.
- **Yahoo Finance:** Market prices and selected market information.
- **S&P 500 company listings:** Company and sector information.

## Project Objectives

This project demonstrates the integration of financial analysis, data engineering, financial modeling, and Generative AI.

The primary objectives are:

1. Automate extraction and normalization of financial data from SEC filings.
2. Build historical and forecasted financial statements.
3. Estimate intrinsic company value using DCF methodology.
4. Apply RAG to extract meaningful insights from SEC filings.
5. Combine quantitative financial analysis with qualitative AI-generated research.

## Future Enhancements

- Improve SEC XBRL concept mapping across different industries.
- Add historical financial statement comparison across multiple companies.
- Enhance DCF sensitivity analysis for WACC and terminal growth assumptions.
- Add scenario-based valuation (Bull, Base, and Bear cases).
- Incorporate comparable company valuation.
- Improve AI-generated investment analysis with financial ratio and valuation context.
- Add portfolio-level stock screening and analysis.

## Disclaimer

This application is intended for educational, research, and informational purposes only.

Financial projections and intrinsic valuations are based on assumptions and historical information. They should not be considered investment recommendations or guarantees of future performance.

---

**Developed using Python, Financial Modeling, SEC EDGAR Data, and Generative AI.**
