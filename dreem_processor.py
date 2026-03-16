import os
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from scipy.signal import welch
import mne
import yasa

from eeg_feature_util import eeg_pre_process, process_eeg_and_extract_features


class DreemProcessor:
    """
    A streamlined processor for Dreem EEG data that handles:
    - File loading and validation
    - Channel processing and renaming
    - Non-wear detection and truncation
    """

    def __init__(
        self,
        spid,
        timezone_str,
        SPID,
        subject_age_at_registration,
        registration_year,
        male,
        logger,
        config,
    ):
        """
        Initializes the DreemProcessor class.

        Args:
            spid (str): Subject ID.
            timezone_str (str): Timezone string for the subject.
            SPID (str): Subject's unique identifier.
            subject_age_at_registration (float): Age of the subject at registration.
            registration_year (int): Year of registration.
            male (bool): Gender of the subject (True for male, False for female).
            logger (logging.Logger): Logger instance for logging messages.
        """
        self.spid = spid
        self.timezone_str = timezone_str
        self.SPID = SPID
        self.age_at_registration = subject_age_at_registration
        self.registration_year = registration_year
        self.male = male

        self.epoch_length = config["epoch_length"]
        self.min_file_size = config["min_file_size"]
        self.eeg_channels = config["eeg_channels"]  # Standard Dreem EEG channels
        self.logger = logger

    def setup_directories(self, base_path, data_path):
        """
        Creates the required directory structure for processing.

        Args:
            base_path (Path): Base directory for output files.
            data_path (Path): Path to the input data directory.

        Returns:
            dict: A dictionary containing paths to the created directories.
        """
        dirs = {
            "edf_in": data_path / self.SPID / "dreem" / "edf",
            "hypno": base_path / "hypno",
            "hypno_yasa": base_path / "hypno" / "yasa",
            "overnight_measures": base_path / "hypno" / "overnight_measures",
            "dreem_hypno": data_path / self.SPID / "dreem" / "hypno",
            "fft": base_path / "fft",
            "eeg_features": base_path / "eeg_features",
            "movement_features": base_path / "movement_features",
            "nonwear": base_path / "nonwear",
        }

        for dir_path in dirs.values():
            os.makedirs(dir_path, exist_ok=True)

        return dirs

    def read_data(self, edf_path, eeg_chan=None):
        """
        Reads EEG data from an EDF file and processes channels.

        Args:
            edf_path (str): Path to the EDF file.
            eeg_chan (list, optional): List of EEG channels to process. Defaults to None.

        Returns:
            tuple: A tuple containing:
                - channel_types (dict): Mapping of channel names to their types.
                - raw_eeg (mne.io.Raw): Processed EEG data.
                - raw_acc (mne.io.Raw): Processed accelerometer data.
                - recording_time (numpy.datetime64): Recording time from the EDF file.
        """
        # Load EEG data
        raw = mne.io.read_raw_edf(edf_path, preload=True)
        print(f"Available channels before processing: {raw.ch_names}")

        # Handle timezone conversion and get date_str
        recording_time = np.datetime64(raw.info["meas_date"])

        print(f"Original recording time from EDF: {recording_time}")

        if eeg_chan is None:
            eeg_channels = [
                "F7-O1",
                "F8-O2",
                "F8-F7",
                "F8-O1",
                "F7-O2",
                # "Fp1-F8",
                # "Fp1-F7",
            ]

        if "accelerometer_x" in raw.ch_names:
            rename_dict = {
                "accelerometer_x": "Resp_x",
                "accelerometer_y": "Resp_y",
                "accelerometer_z": "Resp_z",
                "acc_norm": "acc_norm",
            }
            raw.rename_channels(rename_dict)

        channel_types = {}

        acc_elect = []
        for ch in raw.ch_names:
            if ch in eeg_channels:
                channel_types[ch] = "eeg"
            elif ch.startswith("Resp_") or ch.startswith("acc_"):
                channel_types[ch] = "bio"
                acc_elect.append(ch)
            # Note: leave out the 'Positiongram'

        raw.set_channel_types(channel_types)

        raw_eeg = raw.copy().pick(eeg_channels)
        raw_acc = raw.copy().pick(acc_elect)

        return channel_types, raw_eeg, raw_acc, recording_time

    def detect_nonwear(self, acc_data, bound=1e-6):
        """
        Detects non-wear periods using accelerometer data.

        Args:
            acc_data (mne.io.Raw): Accelerometer data.
            bound (float, optional): Threshold for detecting non-wear. Defaults to 1e-6.

        Returns:
            tuple: A tuple containing:
                - resampled_data (pd.DataFrame): Resampled accelerometer data.
                - nonwear_results (dict): Details of detected non-wear periods.
        """

        min_epoch_length = self.epoch_length / 60
        # resample to epoch length sec and then drop to the data frame
        resampled_data = (
            acc_data.copy()
            .resample(min_epoch_length)
            .to_data_frame(index="time", time_format="datetime")
        )

        resampled_data["count"] = (
            resampled_data.Resp_x.diff().abs()
            + resampled_data.Resp_y.diff().abs()
            + resampled_data.Resp_z.diff().abs()
        )

        # Enhanced non-wear detection with detailed results
        window_duration = 90  # 1 hours in epochs
        upper_bound = (
            0.5 * bound
        )  # note: using the sum of the abs movement so it doesn't cancel our

        nonwear_results = {
            "start_epoch": None,  # Initialize as None instead of empty list
            "segment_details": None,  # Initialize as None instead of empty list
        }

        # Find first non-wear segment
        for start in range(0, len(resampled_data) - window_duration):
            window = resampled_data[start : start + window_duration]
            if np.all(window <= upper_bound):
                # Document the first segment found
                nonwear_results["start_epoch"] = start
                nonwear_results["segment_details"] = {
                    "start_epoch": start,
                    "duration_epochs": window_duration,
                    "mean_movement": float(np.mean(window)),
                    "std_movement": float(np.std(window)),
                }
                break  # Exit loop after finding first segment

        # If no segment found, set start_epoch to length of data
        if nonwear_results["start_epoch"] is None:
            nonwear_results["start_epoch"] = np.nan

        return resampled_data, nonwear_results

    def extract_sleep_movement_features(self, raw_acc, sampling_rate, epoch_length):
        """
        Extracts sleep-related features from 3-axis accelerometer data.

        Parameters:
            raw_acc (mne raw with acc data): containing "Resp_x", "Resp_y", "Resp_z" accelerometer data.
            sampling_rate (int): Sampling rate in Hz.
            epoch_length (int): Duration of each epoch in seconds.

        Returns:
            pandas.DataFrame: Extracted features for each epoch.
        """

        def entropy(signal_data, bins=10):
            """
            Compute entropy of a signal using numpy.

            Parameters:
                signal_data (numpy.ndarray): 1D array of signal values.
                bins (int): Number of bins for histogram.

            Returns:
                float: Entropy value.
            """
            hist, _ = np.histogram(signal_data, bins=bins, density=True)
            hist = hist[hist > 0]  # Remove zero probabilities
            prob = hist / np.sum(
                hist
            )  # Normalize histogram to get probability distribution
            return -np.sum(prob * np.log(prob))  # Compute entropy

        raw_acc.filter(l_freq=None, h_freq=12, picks=["Resp_x", "Resp_y", "Resp_z"])
        accel_data = raw_acc.get_data(picks=["Resp_x", "Resp_y", "Resp_z"])
        start_date = raw_acc.info["meas_date"]
        num_samples_per_epoch = sampling_rate * epoch_length
        total_epochs = accel_data.shape[1] // num_samples_per_epoch

        feature_list = []

        for i in range(int(total_epochs)):
            time_stamp = start_date + timedelta(seconds=i * epoch_length)
            # Extract current epoch data
            start_idx = int(i * num_samples_per_epoch)
            end_idx = int(start_idx + num_samples_per_epoch)
            epoch_data = accel_data[:, start_idx:end_idx]
            # in at least 1 direction
            zero_crossings = len(np.where(np.diff(np.sign(epoch_data)))[0])

            # Compute Acceleration Magnitude
            magnitude = np.sqrt(np.sum(epoch_data**2, axis=0))
            # Time-Domain Features
            activity_median = np.median(magnitude)
            activity_max = np.max(magnitude)
            rms = np.sqrt(np.mean(magnitude**2))
            std_dev = np.std(magnitude)

            movement_entropy = entropy(
                np.histogram(magnitude, bins=10, density=True)[0]
            )

            # Frequency-Domain Features
            freqs, power_spectrum = welch(
                magnitude, fs=sampling_rate, nperseg=num_samples_per_epoch
            )
            total_power = np.sum(power_spectrum[(freqs >= 0.1) & (freqs <= 5)])
            low_power = (
                np.sum(power_spectrum[(freqs >= 0.1) & (freqs < 1)]) / total_power
            )  # Postural adjustments
            high_power = (
                np.sum(power_spectrum[(freqs >= 1) & (freqs <= 5)]) / total_power
            )  # Small limb movements, restless sleep, micro-awakenings

            very_high_power = (
                np.sum(power_spectrum[(freqs > 5) & (freqs <= 10)]) / total_power
            )  # capture tremors / shivering / twitches / jerks / Micro awakenings / REM twitches

            spectral_entropy = entropy(power_spectrum[(freqs >= 0.1) & (freqs <= 10)])

            # Store features for this epoch
            feature_list.append(
                [
                    time_stamp,
                    activity_median,
                    activity_max,
                    rms,
                    std_dev,
                    zero_crossings,
                    movement_entropy,
                    low_power,
                    high_power,
                    very_high_power,
                    total_power,
                    spectral_entropy,
                ]
            )

        # Create DataFrame
        columns = [
            "datetime",
            "activity_median",
            "activity_max",
            "rms_acceleration",
            "std_dev",
            "zero_crossings",
            "movement_entropy",
            "low_freq Power",
            "high_freq Power",
            "very_high_power",
            "total_power",
            "spectral_entropy",
        ]

        df_features = pd.DataFrame(feature_list, columns=columns)

        return df_features

    def perform_sleep_scoring(self, raw_eeg, output_dirs, date_str, config):
        """
        Performs sleep scoring using YASA algorithm.

        Args:
            raw_eeg (mne.io.Raw): EEG data.
            output_dirs (dict): Dictionary of output directories.
            date_str (str): Date string for file naming.
            config (dict): Configuration dictionary for processing options.

        Returns:
            None
        """

        stage_codes = {
            "W": 5,
            "R": 4,
            "N1": 3,
            "N2": 2,
            "N3": 1,
            "?": None,
            np.nan: None,
            None: None,
        }

        yasa_codes = {
            None: -2,
            np.nan: -2,
            "?": -2,
            "W": 0,
            "R": 4,
            "N1": 1,
            "N2": 2,
            "N3": 3,
        }

        dreem_codes = {
            0: "W",
            1: "R",
            2: "N1",
            3: "N2",
            4: "N3",
            -2: None,  # for missing values
        }

        subject_age = (
            raw_eeg.info["meas_date"].year
            - self.registration_year
            + self.age_at_registration
        )

        # YASA scoring
        df_pred_yasa = pd.DataFrame()
        night_measures = {}

        if not (
            os.path.exists(
                f'{output_dirs["hypno_yasa"]}/dreem_yasa_{self.SPID}_{date_str}.csv'
            )
        ) or config.get("overwrite"):
            print(f"Performing YASA scoring on channels: {raw_eeg.ch_names}")
            for channel in raw_eeg.ch_names:
                try:
                    sls = yasa.SleepStaging(
                        raw_eeg,
                        eeg_name=channel,
                        metadata={"age": subject_age, "male": self.male},
                    )

                    y_pred = sls.predict()

                    # TODO: resample the y_pred to if self.epoch_length != 30

                    night_measures[channel] = yasa.sleepstats.sleep_statistics(
                        list(map(lambda x: yasa_codes[x], y_pred)),
                        1 / self.epoch_length,
                    )
                    confidence = sls.predict_proba()
                    confidence.rename(columns=lambda x: f"{channel}_{x}", inplace=True)
                    confidence[f"{channel}_PRED"] = y_pred
                    confidence[f"{channel}_PRED_NUM"] = confidence[
                        f"{channel}_PRED"
                    ].apply(lambda x: stage_codes[x])

                    df_pred_yasa = pd.concat([confidence, df_pred_yasa], axis=1)

                except Exception as e:
                    self.logger.error(
                        f"Error processing channel {channel} with YASA: {e}",
                        exc_info=True,
                    )
                    print(f"Error processing channel {channel} with YASA: {e}")
                    continue

            if not df_pred_yasa.empty:
                # save YASA stageing
                df_pred_yasa["time"] = raw_eeg.info[
                    "meas_date"
                ] + df_pred_yasa.reset_index()["epoch"].apply(
                    lambda x: np.timedelta64(self.epoch_length * x, "s"),
                )
                df_pred_yasa.set_index("time", inplace=True)
                df_pred_yasa.index = df_pred_yasa.index.tz_localize(None)
                df_pred_yasa.to_csv(
                    f'{output_dirs["hypno_yasa"]}/dreem_yasa_{self.SPID}_{date_str}.csv'
                )
                pd.DataFrame(night_measures).to_csv(
                    output_dirs["overnight_measures"]
                    / f"dreem_night_measures_yasa_{self.SPID}_{date_str}.csv",
                    index_label="time",
                )

        else:
            df_pred_yasa = pd.read_csv(
                f'{output_dirs["hypno_yasa"]}/dreem_yasa_{self.SPID}_{date_str}.csv',
                index_col="epoch",
                parse_dates=["time"],
            ).set_index("time")

        # sleep onset period
        dreem_hypno_path = (
            output_dirs["dreem_hypno"] / f"dreem_hypno_{self.SPID}_{date_str}.csv"
        )

        if os.path.exists(dreem_hypno_path):
            dreem_hypno = (
                pd.read_csv(
                    dreem_hypno_path,
                    index_col="time",
                    parse_dates=["time"],
                )
                .rename(columns={"Sleep Stage": "stage_dreem_code"})
                .drop(columns=["Event", "Duration[s]"])
                .fillna(-2)
            )

            dreem_hypno["stage_name"] = list(
                map(lambda x: dreem_codes[x], dreem_hypno["stage_dreem_code"].values)
            )
            dreem_hypno["stage_yasa_code"] = list(
                map(lambda x: yasa_codes[x], dreem_hypno["stage_name"].values)
            )
            dreem_hypno["stage_plot_code"] = list(
                map(lambda x: stage_codes[x], dreem_hypno["stage_name"].values)
            )
            try:
                night_measures = yasa.sleepstats.sleep_statistics(
                    dreem_hypno["stage_yasa_code"].values, 1 / self.epoch_length
                )
                pd.Series(night_measures, name="dreem_measures").to_csv(
                    output_dirs["overnight_measures"]
                    / f"dreem_night_measures_dreem_{self.SPID}_{date_str}.csv"
                )
            except Exception as e:
                self.logger.error(
                    f"Error extracting sleep stats {dreem_hypno_path}: {e}",
                    exc_info=True,
                )
                print(f"Error processing {dreem_hypno_path}: {e}")

        else:
            dreem_hypno = None

    def process_file(self, edf_path, output_dirs, config):
        """
        Processes a single EDF file with configurable processing steps.

        Args:
            edf_path (str): Path to the EDF file.
            output_dirs (dict): Dictionary of output directories.
            config (dict, optional): Configuration dictionary with the following keys:
                - check_file_size (bool): Whether to check minimum file size.
                - process_channels (bool): Whether to process and rename channels.
                - detect_nonwear (bool): Whether to perform non-wear detection.
                - extract_features (bool): Whether to extract EEG features.
                - perform_sleep_scoring (bool): Whether to perform sleep scoring.

        Returns:
            bool: True if processing was successful, False otherwise.
        """
        # Set default configuration if none provided
        if config is None:
            config = {
                "check_file_size": True,
                "process_channels": True,
                "detect_nonwear": True,
                "movement_analysis": True,
                "extract_features": True,
                "perform_sleep_scoring": True,
                "overwrite": True,
                "epoch_length": 30,
            }

        # Check file size if enabled
        if config.get("check_file_size", True):
            if os.path.getsize(edf_path) < self.min_file_size:
                print(f"File {edf_path} is too small, skipping.")
                self.logger.warning(f"File {edf_path} is too small, skipping.")
                return False

        date_str = edf_path.split("_")[-1].replace(".edf", "")

        # read the file and arrange:
        channel_types, raw_eeg, raw_acc, recording_time = self.read_data(edf_path)
        print(f"Selected EEG channels: {raw_eeg.ch_names}")

        # Process accelerometer data and detect non-wear if enabled
        nonwear_info = None
        if config.get("detect_nonwear", True):
            file_name = (
                output_dirs["nonwear"] / f"movement_features_{self.SPID}_{date_str}.csv"
            )
            if not (os.path.exists(file_name)) or config.get("overwrite"):
                acc_channels = (
                    raw_acc.ch_names
                )  # Check if accelerometer channels are present
                if acc_channels:
                    activity_data, nonwear_info = self.detect_nonwear(raw_acc)
                    # Save activity data
                    activity_data.to_csv(file_name, index_label="datetime")
                    # Save non-wear information
                    with open(
                        output_dirs["nonwear"]
                        / f"nonwear_info_{self.SPID}_{date_str}.json",
                        "w",
                    ) as file:
                        file.write(json.dumps(nonwear_info))
            else:
                activity_data = pd.read_csv(file_name, index_col="datetime")
                with open(
                    output_dirs["nonwear"]
                    / f"nonwear_info_{self.SPID}_{date_str}.json",
                    "r",
                ) as file:
                    nonwear_info = json.load(file)

            if not (np.isnan(nonwear_info["start_epoch"])):
                raw_eeg.crop(
                    tmin=0, tmax=nonwear_info["start_epoch"] * self.epoch_length
                )
                print(f"Non-wear segment {nonwear_info['start_epoch']}")

        if config.get("movement_analysis", True):
            if not (
                os.path.exists(
                    output_dirs["movement_features"]
                    / f"sleep_movement_features_{self.SPID}_{date_str}.csv"
                )
            ) or config.get("overwrite"):
                print("Extracting movement features...")

                sleep_movement_features = self.extract_sleep_movement_features(
                    raw_acc,
                    sampling_rate=raw_acc.info["sfreq"],
                    epoch_length=self.epoch_length,
                )

                sleep_movement_features.set_index("datetime").to_csv(
                    output_dirs["movement_features"]
                    / f"sleep_movement_features_{self.SPID}_{date_str}.csv",
                    index_label="datetime",
                )

        # Extract features if features, noise or sleep onset are enabled
        if config.get("extract_features"):
            # if the features were calculated in a previos run read the feature matrix
            if (
                os.path.exists(
                    output_dirs["eeg_features"] / f"features_{self.SPID}_{date_str}.csv"
                )
                and (config.get("overwrite") is False)
                and os.path.exists(
                    output_dirs["fft"] / f"freq_array_{self.SPID}_{date_str}.npy"
                )
            ):
                feature_df = pd.read_csv(
                    output_dirs["eeg_features"]
                    / f"features_{self.SPID}_{date_str}.csv",
                    index_col="datetime",
                )

                psds = np.load(output_dirs["fft"] / f"psd_{self.SPID}_{date_str}.npy")

                f = np.load(output_dirs["fft"] / f"freq_array.npy")
                raw_eeg = eeg_pre_process(raw_eeg)
            else:
                feature_df, psds, f, raw_eeg = process_eeg_and_extract_features(
                    raw_eeg,
                    window=self.epoch_length,
                    spectral=True,
                    time_domain=True,
                )

                feature_df.to_csv(
                    output_dirs["eeg_features"]
                    / f"features_{self.SPID}_{date_str}.csv",
                    index_label="datetime",
                )
                # Save FFT data
                if psds is not None:
                    np.save(
                        output_dirs["fft"] / f"psd_{self.SPID}_{date_str}.npy",
                        psds,
                    )
                    # save also the frequancy array
                    np.save(
                        output_dirs["fft"] / "freq_array.npy",
                        f,
                    )

                    np.save(output_dirs["fft"] / "eeg_channels.npy", raw_eeg.ch_names)

        # Perform sleep scoring if enabled
        if config.get("perform_sleep_scoring", True):

            self.perform_sleep_scoring(raw_eeg, output_dirs, date_str, config)
