import pandas as pd
import numpy as np


def load_data(file_name):
    """
    Load data from a CSV file into a pandas DataFrame,
    with 'n' columns for VPs and one row per interview.
    """

    return pd.read_csv(file_name, index_col=False)


def df_to_long_format(df):
    """
    Collapse individual VP columns into a single column, with 'n' rows per interview.
    """

    id_cols = ["Interview", "CS", "CS_score"]
    vp_cols = [col for col in df.columns if "VP" in col]

    # retain original index by interview number
    df_long = df.copy()
    df_long["Interview"] = df_long.index

    df_long = df_long.melt(
        id_vars=id_cols, value_vars=vp_cols, var_name="VP", value_name="VP_score"
    )
    return df_long.sort_values(by=["Interview", "VP"]).reset_index(drop=True)