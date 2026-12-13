from datasets import load_dataset

def load_dataset_pandas():
    ds_prices = load_dataset(
        "pmoe7/SP_500_Stocks_Data-ratios_news_price_10_yrs",
        data_files="sp500_daily_ratios_20yrs.zip",
        split="train"
    )
    df = ds_prices.to_pandas()
    return df