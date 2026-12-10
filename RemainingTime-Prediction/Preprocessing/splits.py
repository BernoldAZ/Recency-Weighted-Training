"""Train / validation split of the (already test-separated) training cases."""
import pandas as pd


# Copied from Suffix-Prediction/Preprocessing/dataframes_pipeline.py (2026-12-09).
def split_train_val(df,
                    val_len_share,
                    case_id,
                    timestamp):
    """Further split up the training set in the ultimate training set and
    the validation set. This split is carried out after already having
    separated the event log in a final test set, and the training set.
    The fraction of cases, indicated by `val_len_share`, hence pertains
    to the fraction of cases not in the test set, that will be assigned
    to the validation set.

    Just as the training-test split, also the train-validation split is
    an out-of-time split.

    The `val_len_share*100` percent of cases in the current training set
    (`df`) that start the latest, are assigned to the validation set.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing the current training set, after having
        already put aside an out-of-time test set.
    val_len_share : float
        Percentage of cases in the training set that is assigned to the
        validation set. The validation split is performed only after
        having performed the train-test split, and the percentage hence
        indicates the percentage of the training set cases after having
        split the full event log in a training and test set.
    case_id : str
        Column name of the case id.
    timestamp: str
        Column name of the timestamp column.
    """
    # Getting df with 2 cols, case id and the start timestamp for each
    # case
    case_start_df = df.pivot_table(values=timestamp, index=case_id, aggfunc='min').reset_index().sort_values(by=timestamp, ascending=True).reset_index(drop=True)
    ordered_id_list = list(case_start_df[case_id])

    # Get first validation case index
    first_val_case_id = int(len(ordered_id_list)*(1-val_len_share))

    # Get lists of case ids to be assigned to val and train set
    val_case_ids = ordered_id_list[first_val_case_id:]
    train_case_ids = ordered_id_list[:first_val_case_id]

    # Final train-val split
    train_set = df[df[case_id].isin(train_case_ids)].copy().reset_index(drop=True)
    val_set = df[df[case_id].isin(val_case_ids)].copy().reset_index(drop=True)

    return train_set, val_set
