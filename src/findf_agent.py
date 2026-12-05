from dotenv import load_dotenv
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI


load_dotenv()

def create_financial_agent(llm_model, ratio_df, val_df):
    """
    Creating a Financial agent with calculated financial calculations
    """
    return create_pandas_dataframe_agent(
        llm=ChatOpenAI(model=llm_model, temperature=0),
        df=[ratio_df, val_df],
        agent_type="tool-calling",
        verbose=True,
        allow_dangerous_code=True,
    )

# if __name__ == "__main__":
#     llm = "gpt-4o"
#     financial_agent = create_financial_agent(
#         llm,
#         income_df,
#         balance_df,
#         cashflow_df,
#     )

#     result = financial_agent.invoke({
#         "input": (
#             "Compare revenue growth and ROIC across "
#             "the historical and forecast periods."
#         )
#     })

#     print(result["output"])