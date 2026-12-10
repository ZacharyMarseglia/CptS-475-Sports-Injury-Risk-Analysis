import pandas as pd
import numpy as np


def _normalize_name(series: pd.Series) -> pd.Series:
    def _clean(value):
        if not isinstance(value, str):
            return ""
        text = value.strip()
        if "," in text:
            last, first = text.split(",", 1)
            text = f"{first.strip()} {last.strip()}"
        return " ".join(text.lower().split())

    return series.apply(_clean)


def process_and_clean_nba_data(df_gamelogs, df_injuries):
    """
    Cleans and merges NBA game logs with injury records.
    """
    print("[Clean Data] Processing and cleaning NBA game logs and injuries...")

    df_gamelogs = df_gamelogs.copy()
    df_injuries = df_injuries.copy()

    # Standardize column names and dates if necessary
    df_gamelogs["GAME_DATE"] = pd.to_datetime(df_gamelogs["GAME_DATE"], errors="coerce")
    df_injuries["DATE"] = pd.to_datetime(df_injuries["DATE"], errors="coerce")

    # Clean and flip "Last, First" injury names to match "First Last" game logs
    df_gamelogs["PLAYER_NAME_LOWER"] = _normalize_name(df_gamelogs["PLAYER_NAME"])
    df_injuries["PLAYER_LOWER"] = _normalize_name(df_injuries["PLAYER"])

    # Create injury indicator flag on exact match date
    df_injuries["is_injured_today"] = 1

    injuries_dedup = (
        df_injuries.dropna(subset=["PLAYER_LOWER", "DATE"])
        .drop_duplicates(subset=["PLAYER_LOWER", "DATE"], keep="first")
        [["PLAYER_LOWER", "DATE", "STATUS", "REASON", "is_injured_today"]]
    )

    # Merge game logs with injuries on player and date
    merged = pd.merge(
        df_gamelogs,
        injuries_dedup,
        left_on=["PLAYER_NAME_LOWER", "GAME_DATE"],
        right_on=["PLAYER_LOWER", "DATE"],
        how="left",
    )

    merged["is_injured_today"] = merged["is_injured_today"].fillna(0).astype(int)

    print(f"[Clean Data] Merged dataset shape: {merged.shape}")
    print(f"[Clean Data] Matched injury rows (is_injured_today=1): {merged['is_injured_today'].sum()}")
    return merged