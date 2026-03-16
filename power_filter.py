import os
import sys
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


def round_to_30s(dt):
    seconds = dt.second
    if seconds < 15:
        return dt.replace(second=0)
    elif seconds < 45:
        return dt.replace(second=30)
    else:
        return (dt + pd.Timedelta(minutes=1)).replace(second=0)


def average_features_over_channels(df, feature_list, metadata_columns):
    """
    Averages the features over the channels.
    """
    df_mean = []

    for feature in sorted(set(feature_list)):
        feature_data = df.loc[:, df.columns.str.contains(feature)]
        feature_mean = pd.Series(np.nanmean(feature_data, axis=1), index=df.index, name=feature)
        df_mean.append(feature_mean)

    df_mean = pd.concat(df_mean, axis=1)
    df_mean = pd.concat([df_mean, df[metadata_columns]], axis=1)
    return df_mean


def create_features_stats(
    df_combined: pd.DataFrame, channels: list, features: list, time_window: tuple, quantile: float
):
    # Filter based on time window
    df_window = df_combined[
        (df_combined["epoch_relative_to_so"] >= time_window[0])
        & (df_combined["epoch_relative_to_so"] <= time_window[1])
    ]

    if not isinstance(channels, (list, tuple, set)):
        raise TypeError("`channels` must be a list, tuple, or set of channel names.")
    if not isinstance(features, (list, tuple, set)):
        raise TypeError("`features` must be a list, tuple, or set of feature names.")

    selected_cols = [
        col
        for col in df_window.columns
        if any(ch in col for ch in channels) and any(feat in col for feat in features)
    ]

    stats = {}
    for feature in features:
        feature_cols = [col for col in selected_cols if feature in col]
        if feature_cols:
            median = df_window[feature_cols].median().min()
            quantile_min = df_window[feature_cols].quantile(quantile).min()
            stats[feature] = {
                "median": median,
                "iqr": quantile_min - median,
            }

    df_stats = pd.DataFrame(stats).T.reset_index().rename(columns={"index": "feature"})
    return df_stats


def flag_noisy_epochs(
    df_features_stats, df_features, channels, iqr_threshold=3, epochs_from_onset=240, epochs_pre_onset=-20
):
    """
    Flags noisy epochs in EEG data based on deviation from median ± iqr_threshold * IQR.
    """
    df_features_stats = df_features_stats.set_index("feature")
    features = df_features_stats.index.values
    noise_flags = []

    for feature in features:
        upper_threshold = df_features_stats.loc[feature, "median"] + (
            df_features_stats.loc[feature, "iqr"] * iqr_threshold
        )
        columns = [f"{feature}_{channel}" for channel in channels]

        noise_flags_feature = df_features[columns] > upper_threshold
        noise_flags_feature = noise_flags_feature.rename(lambda x: f"noise_flag_{x}", axis=1)
        noise_flags.append(noise_flags_feature)

    df_noise_flags = pd.concat(noise_flags, axis=1)

    for channel in channels:
        df_noise_flags[channel] = (
            df_noise_flags[
                [col for col in df_noise_flags.columns if channel in col]
            ].sum(axis=1)
            > 0
        )

    df_noise_flags["excluded_epoch"] = df_noise_flags[
        [col for col in df_noise_flags[channels]]
    ].all(axis=1)

    df_noise_flags["datetime"] = df_features["datetime"]
    df_noise_flags["date"] = df_features["date"]
    df_noise_flags["epoch_relative_to_so"] = df_features["epoch_relative_to_so"]
    df_noise_flags["minutes_to_sleep_onset"] = df_features["minutes_to_sleep_onset"]

    flagged_epochs_percentage = (
        100
        * df_noise_flags.groupby("date")["excluded_epoch"].sum()
        / df_noise_flags.groupby("date")["excluded_epoch"].count()
    )

    selected_time_range = df_noise_flags.query(
        f"(epoch_relative_to_so >= {epochs_pre_onset}) and (epoch_relative_to_so < {epochs_from_onset})"
    )
    flagged_epochs_first = selected_time_range.groupby("date")["excluded_epoch"].sum()
    flagged_epochs_first_percentage = (
        100 * flagged_epochs_first / selected_time_range.groupby("date")["excluded_epoch"].count()
    )

    df_summary = pd.DataFrame(
        {
            "flagged_epochs_percentage_overall": flagged_epochs_percentage.to_dict(),
            f"flagged_epochs_first_{epochs_from_onset}": flagged_epochs_first.to_dict(),
            f"flagged_epochs_first_{epochs_from_onset}_percentage": flagged_epochs_first_percentage.to_dict(),
        }
    ).reset_index().rename(columns={"index": "date"})

    return df_noise_flags, df_summary


def load_feature_file_data(feature_file_path, df_algo, error_log):
    df_features = pd.read_csv(feature_file_path, parse_dates=["datetime"])
    # Round to nearest 30s boundary to avoid duplicate timestamps at 15/45s
    df_features["datetime"] = df_features["datetime"].apply(round_to_30s)

    date_str = feature_file_path.stem.split("_")[2]
    date = pd.to_datetime(date_str).date()
    if date not in df_algo["date"].dt.date.values:
        print(f"Date {date} not found in df_algo. Skipping file {feature_file_path}.")
        error_log[feature_file_path] = f"Date {date} not found in df_algo."
        return pd.DataFrame()

    SO = df_algo.loc[df_algo["date"].dt.date == date, "SO"].values[0]

    if pd.isna(SO):
        print(f"SO is NaT for date {date}. Skipping file {feature_file_path}.")
        error_log[feature_file_path] = f"SO is NaT for date {date}."
        return pd.DataFrame()

    SO = round_to_30s(pd.to_datetime(SO))
    df_features["minutes_to_sleep_onset"] = (
        df_features["datetime"] - SO
    ) / pd.Timedelta("1 minute")

    SO_index = df_features[df_features["datetime"] >= SO].index[0]
    df_features["epoch_relative_to_so"] = df_features.index - SO_index
    df_features["date"] = date

    assert all(df_features["epoch_relative_to_so"] / 2 == df_features["minutes_to_sleep_onset"])

    return df_features


def main_step_one(
    subject,
    feature_path,
    df_algo_all,
    channels,
    selected_features,
    stat_time_range=(0, 120),
    quantile=0.75,
    iqr_threshold=2,
    epochs_from_onset=240,
    epochs_pre_onset=-20,
):
    error_log = {}

    subject_path = feature_path / subject
    features_dir = subject_path / "eeg_features"

    output_path = subject_path / "noise_step_one"
    os.makedirs(output_path, exist_ok=True)
    feature_stats = output_path / f"feature_stats_{subject}_step_one.csv"
    output_file_summary = output_path / f"filter_summary_{subject}_step_one.csv"
    output_file_df = output_path / f"df_noise_{subject}_step_one.csv"
    output_file_results = output_path / f"clean_features_{subject}_step_one.csv"

    feature_files = list(features_dir.glob("features_*_*.csv"))

    if len(feature_files) < 4:
        print(f"Not enough feature files for {subject}.")
        if len(sys.argv) > 1:
            sys.exit(1)
        else:
            return None, None, None, None, None

    df_algo_subject = df_algo_all.loc[df_algo_all.SPID == subject].copy()
    all_feature_dfs = [
        load_feature_file_data(file, df_algo_subject, error_log)
        for file in feature_files
    ]
    df_combined = pd.concat(all_feature_dfs, ignore_index=True).reset_index(drop=True)

    if parameters["processing_steps"]["skip_existing_part_1"]:
        if output_file_results.exists():
            print(f"File {output_file_results} already exists. Skipping...")
            if len(sys.argv) > 1:
                sys.exit(1)
            else:
                return (
                    df_combined,
                    pd.read_csv(output_file_results),
                    pd.read_csv(output_file_summary),
                    pd.read_csv(output_file_df),
                    None,
                )

    df_features_stats = create_features_stats(
        df_combined, channels, selected_features, time_window=stat_time_range, quantile=quantile
    )

    df_noise_flags, summary = flag_noisy_epochs(
        df_features_stats,
        df_combined,
        channels,
        iqr_threshold=iqr_threshold,
        epochs_from_onset=epochs_from_onset,
        epochs_pre_onset=epochs_pre_onset,
    )

    if not df_noise_flags.empty:
        df_features_stats.to_csv(feature_stats)
        print(f"Saved feature stats to {feature_stats}")
        df_noise_flags.to_csv(output_file_df)
        print(f"Saved noise flags to {output_file_df}")
        summary.to_csv(output_file_summary)
        print(f"Saved summary stats to {output_file_summary}")

    # Replace rejected channel data with NaNs
    df_clean = []
    for channel in channels:
        channel_data = df_combined.loc[:, df_combined.columns.str.contains(channel)]
        channel_data.loc[df_noise_flags[channel], :] = np.nan
        df_clean.append(channel_data)

    df_clean = pd.concat(df_clean, axis=1)
    df_clean = pd.concat(
        [
            df_clean,
            df_combined[["minutes_to_sleep_onset", "epoch_relative_to_so", "date", "datetime"]],
            df_noise_flags[["excluded_epoch"]],
        ],
        axis=1,
    )
    df_clean.to_csv(output_file_results)
    print(f"Saved clean features to {output_file_results}")

    return df_combined, df_clean, summary, df_noise_flags, error_log


def plot_mean_features(data_mean_features, features, plot_range, save_path):
    start, end = plot_range
    range_data = data_mean_features[
        (data_mean_features["epoch_relative_to_so"] >= start)
        & (data_mean_features["epoch_relative_to_so"] < end)
    ]

    range_data = (
        range_data.drop(columns=["date", "datetime", "epoch_relative_to_so"])
        .groupby(["subject", "minutes_to_sleep_onset"])
        .mean()
        .reset_index()
    )

    ncols = int(np.ceil(len(features) / 2))
    fig, axes = plt.subplots(nrows=2, ncols=ncols, figsize=(20, 10))

    for i, feature in enumerate(features):
        ax = axes[i // ncols, i % ncols]
        sns.lineplot(
            data=range_data,
            x="minutes_to_sleep_onset",
            y=feature,
            ax=ax,
            label=f"{feature} mean",
            color="navy",
            alpha=0.5,
            errorbar=("ci", 95),
            estimator="mean",
        )
        ax.set_title("")
        ax.set_xlabel("Time (minutes)")
        ax.set_ylabel("")
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_subject_features(data_mean_features, features, plot_range, save_path):
    start, end = plot_range
    range_data = data_mean_features[
        (data_mean_features["epoch_relative_to_so"] >= start)
        & (data_mean_features["epoch_relative_to_so"] < end)
    ]

    range_data = (
        range_data.drop(columns=["date", "datetime", "epoch_relative_to_so"])
        .groupby(["subject", "minutes_to_sleep_onset"])
        .mean()
        .reset_index()
    )

    ncols = int(np.ceil(len(features) / 2))
    fig, axes = plt.subplots(nrows=2, ncols=ncols, figsize=(20, 10))

    for i, feature in enumerate(features):
        ax = axes[i // ncols, i % ncols]
        sns.lineplot(
            data=range_data,
            x="minutes_to_sleep_onset",
            y=feature,
            ax=ax,
            label=f"{feature} mean",
            color="navy",
            alpha=0.5,
            lw=0.5,
            hue="subject",
            legend=False,
        )
        ax.set_title(f"{feature}")
        ax.set_xlabel("Time (minutes)")
        ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":

    with open("dreem_processing/parameters.yaml", "r") as file:
        parameters = yaml.safe_load(file)

    feature_path = Path(parameters["OUTPUT_PATH"])
    metadata_path = Path(parameters["METADATA_PATH"])

    selected_features = parameters["data_cleaning_parameters"]["selected_features"]
    channels = parameters["data_cleaning_parameters"]["channels"]
    stat_time_range = parameters["data_cleaning_parameters"]["stat_time_range"]
    quantile = parameters["data_cleaning_parameters"]["quantile"]
    iqr_threshold = parameters["data_cleaning_parameters"]["iqr_threshold"]
    epochs_from_onset = parameters["data_cleaning_parameters"]["epochs_from_onset"]
    epochs_pre_onset = parameters["data_cleaning_parameters"]["epochs_pre_onset"]

    features = parameters["data_cleaning_parameters"]["features_step_two"]
    features_to_filter = parameters["data_cleaning_parameters"]["features_to_filter"]
    percentile_max = parameters["data_cleaning_parameters"]["percentile_max"]
    time_range_step_two = parameters["data_cleaning_parameters"]["time_range_step_two"]

    step_one_path = feature_path.parent / "step_one_results"
    os.makedirs(step_one_path, exist_ok=True)

    step_two_path = feature_path.parent / "step_two_results"
    os.makedirs(step_two_path, exist_ok=True)

    cols_step_two = [
        "relative_power_delta",
        "relative_power_theta",
        "relative_power_alpha",
        "relative_power_beta",
        "spectral_slope",
        "absolute_delta",
        "absolute_theta",
        "absolute_alpha",
        "absolute_beta",
    ]

    # Load required metadata
    subjects_data = pd.read_csv(metadata_path / "subjects_ids.csv")
    subjects_data = subjects_data.merge(
        pd.read_csv(metadata_path / "SSP_participants.csv"), on="SPID", how="left"
    )

    if parameters["processing_steps"]["SO_algorithm"] == "dreem":
        df_algo_all = pd.read_csv(metadata_path / "df_dreem_git.csv")
        df_algo_all["SO"] = df_algo_all["SO"].apply(lambda x: str(x)[:-6])
        df_algo_all["SO"] = pd.to_datetime(df_algo_all["SO"])
        df_algo_all["date"] = pd.to_datetime(df_algo_all["date"])

    if parameters["processing_steps"]["SO_algorithm"] == "YASA":
        df_algo_all = pd.read_csv(metadata_path / "df_yasa_all.csv")
        df_algo_all["SO"] = pd.to_datetime(df_algo_all["SO"])
        df_algo_all["date"] = pd.to_datetime(df_algo_all["date"])

    # -------------------------------------------------------------------------
    # Single-subject mode: called with a subject index argument
    # -------------------------------------------------------------------------
    if len(sys.argv) > 1:
        i = int(sys.argv[1])
        subject = subjects_data.SPID[i]
        print(f"Processing subject {subject} for rejected epoch stats...")
        main_step_one(
            subject,
            feature_path,
            df_algo_all,
            channels,
            selected_features,
            stat_time_range,
            quantile=quantile,
            iqr_threshold=iqr_threshold,
            epochs_from_onset=epochs_from_onset,
            epochs_pre_onset=epochs_pre_onset,
        )
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Step One: per-subject noise detection
    # -------------------------------------------------------------------------
    subjects_data_all = []
    clean_data_step_one = []
    summary_step_one = []
    df_noise_flags_step_one = []
    rejected_subjects_recording = []
    error_logs = {}

    for subject in tqdm(subjects_data.SPID, desc="Processing subjects"):
        subject_data, clean_data, summary, df_noise_flags, error_log = main_step_one(
            subject,
            feature_path,
            df_algo_all,
            channels,
            selected_features,
            stat_time_range,
            quantile=quantile,
            iqr_threshold=iqr_threshold,
            epochs_from_onset=epochs_from_onset,
            epochs_pre_onset=epochs_pre_onset,
        )

        error_logs[subject] = error_log

        if clean_data is None:
            rejected_subjects_recording.append(subject)
            continue

        clean_data["subject"] = subject
        clean_data_step_one.append(clean_data)
        summary["subject"] = subject
        summary_step_one.append(summary)
        df_noise_flags["subject"] = subject
        df_noise_flags_step_one.append(df_noise_flags)
        subject_data["subject"] = subject
        subjects_data_all.append(subject_data)

    # Plot raw features before filtering
    subjects_data_all = pd.concat(subjects_data_all, ignore_index=True)

    raw_data_step_one_mean_features = average_features_over_channels(
        subjects_data_all,
        selected_features + features,
        ["minutes_to_sleep_onset", "epoch_relative_to_so", "date", "datetime", "subject"],
    )

    plot_mean_features(
        raw_data_step_one_mean_features,
        features,
        time_range_step_two,
        step_one_path / "raw_features_step_one.png",
    )
    plot_subject_features(
        raw_data_step_one_mean_features,
        features,
        time_range_step_two,
        step_one_path / "raw_features_step_one_subject.png",
    )

    # Aggregate Step One results
    clean_data_step_one = pd.concat(clean_data_step_one, ignore_index=True)
    summary_step_one = pd.concat(summary_step_one, ignore_index=True)
    df_noise_flags_step_one = pd.concat(df_noise_flags_step_one, ignore_index=True)

    step_summary_table = {}
    step_summary_table["starting_point"] = {"subjects": len(subjects_data.SPID)}

    # Reject nights with >30% flagged epochs in the first N epochs after sleep onset
    summary_step_one["rejected_night"] = (
        summary_step_one[f"flagged_epochs_first_{epochs_from_onset}_percentage"] > 30
    )
    rejected_nights_step_one = summary_step_one["rejected_night"].sum()
    nights_per_subject_after_rejection = (
        summary_step_one[~summary_step_one["rejected_night"]]
        .groupby("subject")
        .count()[["rejected_night", "date"]]
    )
    nights_per_subject_after_rejection["reject"] = (
        nights_per_subject_after_rejection["rejected_night"] < 3
    )

    print(nights_per_subject_after_rejection[nights_per_subject_after_rejection["reject"]])
    rejected_subjects_step_one = sum(nights_per_subject_after_rejection["reject"])

    step_summary_table["step_one"] = {
        "subjects": clean_data_step_one["subject"].nunique(),
        "nights": clean_data_step_one.set_index(["subject", "date"]).index.nunique(),
        "epochs": df_noise_flags_step_one["excluded_epoch"].count(),
        "flagged_epochs": df_noise_flags_step_one["excluded_epoch"].sum(),
        f"total_epochs_first_{epochs_from_onset}": (
            summary_step_one[f"flagged_epochs_first_{epochs_from_onset}"].count() * epochs_from_onset
        ),
        f"flagged_epochs_first_{epochs_from_onset}": (
            summary_step_one[f"flagged_epochs_first_{epochs_from_onset}"].sum()
        ),
        "subjects_less_than_three_nights": len(rejected_subjects_recording),
        "reject_nights": rejected_nights_step_one,
        "reject_subjects": rejected_subjects_step_one,
    }

    # Apply night and subject exclusions
    clean_data_step_one = clean_data_step_one.set_index(["subject", "date"])
    summary_step_one = summary_step_one.set_index(["subject", "date"])
    keep_nights = summary_step_one[~summary_step_one["rejected_night"]].index
    clean_data_step_one = (
        clean_data_step_one.loc[keep_nights, :].reset_index(drop=False).set_index(["subject"])
    )
    step_summary_table["step_one"]["after_nights_rejection"] = len(clean_data_step_one)

    keep_subjects = nights_per_subject_after_rejection[
        ~nights_per_subject_after_rejection["reject"]
    ].index
    print(nights_per_subject_after_rejection[nights_per_subject_after_rejection["reject"]].index)
    clean_data_step_one = clean_data_step_one.loc[keep_subjects, :].reset_index(drop=False)
    step_summary_table["step_one"]["after_subject_rejection"] = len(clean_data_step_one)

    summary_step_one = summary_step_one.merge(
        subjects_data, left_on="subject", right_on="SPID", how="left"
    )

    summary_step_one.to_csv(step_one_path / "summary_step_one.csv")
    print(f"Saved summary step one to {step_one_path / 'summary_step_one.csv'}")
    clean_data_step_one.to_csv(step_one_path / "clean_data_step_one.csv")
    print(f"Saved clean data step one to {step_one_path / 'clean_data_step_one.csv'}")
    df_noise_flags_step_one.to_csv(step_one_path / "df_noise_flags_step_one.csv")
    print(f"Saved df noise flags step one to {step_one_path / 'df_noise_flags_step_one.csv'}")
    pd.Series(step_summary_table["step_one"]).to_csv(step_one_path / "step_summary_table.csv")

    clean_data_step_one_mean_features = average_features_over_channels(
        clean_data_step_one,
        selected_features + features,
        ["minutes_to_sleep_onset", "epoch_relative_to_so", "date", "datetime", "subject"],
    )

    plot_mean_features(
        clean_data_step_one_mean_features,
        features,
        time_range_step_two,
        step_one_path / "clean_features_step_one.png",
    )
    plot_subject_features(
        clean_data_step_one_mean_features,
        features,
        time_range_step_two,
        step_one_path / "clean_features_step_one_subject.png",
    )
    clean_data_step_one_mean_features.to_csv(
        step_one_path / "clean_data_step_one_mean_features.csv"
    )

    ssp_data = pd.read_csv(metadata_path / "SSP_participants.csv")

    report = clean_data_step_one_mean_features.merge(
        ssp_data, left_on="subject", right_on="SPID", how="left"
    )

    report["asd"] = report["asd"].astype("boolean")
    print("Missing ASD labels:", report["asd"].isna().sum())
    print(f'Number of SPIDs: {report["subject"].nunique()}')
    print(f'Number of ASD: {report.loc[report["asd"] == True, "subject"].nunique()}')
    print(f'Number of NASD: {report.loc[report["asd"] == False, "subject"].nunique()}')
    nights = report.drop_duplicates(subset=["subject", "date"])
    print(f'Number of nights ASD: {nights[nights["asd"] == True].shape[0]}')
    print(f'Number of nights NASD: {nights[nights["asd"] == False].shape[0]}')

    print(f"Saved clean data step one to {step_one_path / 'clean_data_step_one_mean_features.csv'}")

    # -------------------------------------------------------------------------
    # Step Two: global cross-subject threshold filtering
    # -------------------------------------------------------------------------

    clean_data_step_one_stat_range = clean_data_step_one_mean_features.query(
        f"(epoch_relative_to_so >= {time_range_step_two[0]}) and "
        f"(epoch_relative_to_so < {time_range_step_two[1]})"
    )
    clean_data_step_one_stat_range.to_csv(
        step_two_path / "clean_data_step_one_stat_range.csv", index=False
    )

    global_thresholds = clean_data_step_one_stat_range[features_to_filter].quantile(percentile_max)

    clean_data_step_two = clean_data_step_one_mean_features.copy()
    nan_mask = pd.Series(False, index=clean_data_step_two.index)

    feature_threshold = {}
    for feature in features_to_filter:
        threshold = global_thresholds[feature]
        feature_mask = clean_data_step_two[feature] > threshold
        feature_threshold[feature] = threshold
        nan_mask = nan_mask | feature_mask

    clean_data_step_two.loc[nan_mask, cols_step_two] = np.nan
    clean_data_step_two["excluded_epoch"] = nan_mask

    metadata_cols = ["minutes_to_sleep_onset", "epoch_relative_to_so", "date", "datetime", "subject"]
    new_metadata = clean_data_step_one.loc[
        :, [col for col in metadata_cols if col not in clean_data_step_two.columns]
    ]
    clean_data_step_two = pd.concat([clean_data_step_two, new_metadata], axis=1)

    clean_data_step_two_first = clean_data_step_two.query(
        f"epoch_relative_to_so >= {epochs_pre_onset} and epoch_relative_to_so < {epochs_from_onset}"
    )

    summary_step_two = {}
    summary_step_two[f"flagged_epochs_first_{epochs_from_onset}"] = (
        clean_data_step_two_first.groupby(["subject", "date"])["excluded_epoch"].sum().to_dict()
    )
    summary_step_two[f"flagged_epochs_first_{epochs_from_onset}_percent"] = (
        clean_data_step_two_first.groupby(["subject", "date"])["excluded_epoch"].mean() * 100
    ).to_dict()

    summary_step_two = pd.DataFrame(summary_step_two)
    summary_step_two["rejected_nights"] = (
        summary_step_two[f"flagged_epochs_first_{epochs_from_onset}_percent"] > 30
    )

    remaining_nights = summary_step_two.loc[~summary_step_two["rejected_nights"], :]

    rejected_subjects = (
        remaining_nights.reset_index(drop=False)
        .groupby(["level_0"])["level_1"]
        .count()
        < 3
    )

    step_summary_table["step_two"] = {
        "subjects": clean_data_step_two["subject"].nunique(),
        "nights": clean_data_step_two.set_index(["subject", "date"]).index.nunique(),
        "epochs": clean_data_step_two["excluded_epoch"].count(),
        "flagged_epochs": (
            clean_data_step_two["excluded_epoch"].sum()
            - clean_data_step_one["excluded_epoch"].sum()
        ),
        f"total_epochs_first_{epochs_from_onset}": (
            summary_step_two[f"flagged_epochs_first_{epochs_from_onset}"].count()
            * epochs_from_onset
        ),
        f"flagged_epochs_first_{epochs_from_onset}": (
            summary_step_two[f"flagged_epochs_first_{epochs_from_onset}"].sum()
        ),
        "reject_nights": summary_step_two["rejected_nights"].sum(),
        "reject_subjects": rejected_subjects.sum(),
    }

    clean_data_step_two = clean_data_step_two.set_index(["subject", "date"])
    clean_data_step_two = clean_data_step_two.loc[remaining_nights.index, :].reset_index(drop=False)

    keep_subjects = rejected_subjects[~rejected_subjects].index
    print(rejected_subjects[rejected_subjects])
    clean_data_step_two = (
        clean_data_step_two.set_index(["subject"]).loc[keep_subjects, :].reset_index(drop=False)
    )
    clean_data_step_two = clean_data_step_two.reset_index().rename(columns={"level_0": "subject"})

    summary_step_two = summary_step_two.reset_index().rename(
        columns={"level_0": "SPID", "level_1": "date"}
    )
    summary_step_two = summary_step_two.merge(subjects_data, on="SPID", how="left")

    pd.Series(step_summary_table["step_two"]).to_csv(step_two_path / "step_summary_table.csv")
    print(f"Saved step two summary table to {step_two_path / 'step_summary_table.csv'}")

    summary_step_two.to_csv(step_two_path / "summary_step_two.csv")
    print(f"Saved summary step two to {step_two_path / 'summary_step_two.csv'}")

    clean_data_step_two.to_csv(step_two_path / "clean_data_step_two.csv")
    print(f"Saved clean data step two to {step_two_path / 'clean_data_step_two.csv'}")

    plot_mean_features(
        clean_data_step_two,
        cols_step_two,
        time_range_step_two,
        step_two_path / "clean_features_step_two_no_interp.png",
    )
    plot_subject_features(
        clean_data_step_two,
        cols_step_two,
        time_range_step_two,
        step_two_path / "clean_features_step_two_no_interp_subject.png",
    )

    # Interpolate remaining NaNs within each subject/night
    clean_data_step_two_interp = (
        clean_data_step_two.groupby(["subject", "date"])[cols_step_two]
        .apply(lambda x: x.interpolate(method="linear", axis=0))
        .reset_index(drop=False)
    )

    clean_data_step_two_interp = pd.concat(
        [
            clean_data_step_two_interp,
            clean_data_step_two[["minutes_to_sleep_onset", "epoch_relative_to_so", "datetime"]],
        ],
        axis=1,
    )

    plot_mean_features(
        clean_data_step_two_interp,
        cols_step_two,
        time_range_step_two,
        step_two_path / "clean_features_step_two_interp.png",
    )
    plot_subject_features(
        clean_data_step_two_interp,
        cols_step_two,
        time_range_step_two,
        step_two_path / "clean_features_step_two_interp_subject.png",
    )

    report = clean_data_step_two.merge(
        ssp_data, left_on="subject", right_on="SPID", how="left"
    )
    report["asd"] = report["asd"].astype("boolean")
    print("Missing ASD labels:", report["asd"].isna().sum())
    print(f'Number of SPIDs: {report["subject"].nunique()}')
    print(f'Number of ASD: {report.loc[report["asd"] == True, "subject"].nunique()}')
    print(f'Number of NASD: {report.loc[report["asd"] == False, "subject"].nunique()}')
    nights = report.drop_duplicates(subset=["subject", "date"])
    print(f'Number of nights ASD: {nights[nights["asd"] == True].shape[0]}')
    print(f'Number of nights NASD: {nights[nights["asd"] == False].shape[0]}')

    clean_data_step_two_interp.to_csv(
        step_two_path / f"clean_data_step_two_interp_{int(percentile_max*100)}"
                        f"_{abs(epochs_pre_onset)}_{epochs_from_onset}.csv"
    )
    print(f"Saved interpolated clean data step two to {step_two_path}")

    features_before_interp = len(clean_data_step_two) - clean_data_step_two[cols_step_two].isna().sum()
    features_after_interp = len(clean_data_step_two) - clean_data_step_two_interp[cols_step_two].isna().sum()
    features_before_interp.to_csv(step_two_path / "features_epoch_before_interp.csv")
    features_after_interp.to_csv(step_two_path / "features_epoch_after_interp.csv")

    # Save the parameter snapshot alongside the results
    with open(step_two_path / "parameters.yaml", "w") as file:
        yaml.dump(parameters, file)
    print(f"Saved parameters to {step_two_path / 'parameters.yaml'}")
