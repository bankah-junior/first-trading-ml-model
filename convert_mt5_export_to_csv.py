"""
Convert an MT5 history export (tab-separated, headers like <DATE>, <TIME>)
into a standard comma-separated CSV.

Usage:
    python convert_mt5_export_to_csv.py XAUUSD_M5.csv
    python convert_mt5_export_to_csv.py XAUUSD_M5.csv -o XAUUSD_M5_clean.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def load_mt5_export(input_path: Path) -> pd.DataFrame:
    """Read the tab-separated MT5 export into a DataFrame."""
    return pd.read_csv(input_path, sep="\t")


def clean_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Turn '<DATE>' into 'date', '<TICKVOL>' into 'tick_volume', etc."""
    renamed_columns = {
        "<DATE>": "date",
        "<TIME>": "time",
        "<OPEN>": "open",
        "<HIGH>": "high",
        "<LOW>": "low",
        "<CLOSE>": "close",
        "<TICKVOL>": "tick_volume",
        "<VOL>": "real_volume",
        "<SPREAD>": "spread",
    }
    return dataframe.rename(columns=renamed_columns)


def combine_date_and_time_into_datetime(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Merge the separate date and time columns into one 'datetime' column."""
    combined_datetime = pd.to_datetime(
        dataframe["date"] + " " + dataframe["time"],
        format="%Y.%m.%d %H:%M:%S",
    )
    dataframe = dataframe.drop(columns=["date", "time"])
    dataframe.insert(0, "datetime", combined_datetime)
    return dataframe


def convert_mt5_export_to_csv(input_path: Path, output_path: Path) -> None:
    dataframe = load_mt5_export(input_path)
    dataframe = clean_column_names(dataframe)
    dataframe = combine_date_and_time_into_datetime(dataframe)
    dataframe = dataframe.sort_values("datetime").reset_index(drop=True)
    dataframe.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Saved {len(dataframe):,} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MT5 export to clean CSV")
    parser.add_argument("input_file", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None)
    arguments = parser.parse_args()

    output_path = arguments.output or arguments.input_file.with_name(
        arguments.input_file.stem + "_clean.csv"
    )
    convert_mt5_export_to_csv(arguments.input_file, output_path)


if __name__ == "__main__":
    main()
