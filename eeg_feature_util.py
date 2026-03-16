"""help functions for eeg preprocessing and feature extraction"""

from typing import List, Union
import numpy as np
import pandas as pd
from scipy import stats, signal
import mne


def eeg_pre_process(raw_eeg):
    raw_eeg.load_data()
    raw_eeg.filter(l_freq=0.5, h_freq=25)

    raw_eeg = mne.set_bipolar_reference(
        raw_eeg,
        anode="F7-O1",
        cathode="F7-O2",
        ch_name="O2-O1",
        drop_refs=False,
    )

    raw_eeg = mne.set_bipolar_reference(
        raw_eeg,
        anode="O2-O1",
        cathode="F8-F7",
        ch_name="O-F-R-L",
        drop_refs=False,
    )

    raw_eeg = mne.set_bipolar_reference(
        raw_eeg,
        anode="F8-O1",
        cathode="F7-O2",
        ch_name="O-F-cross",
        drop_refs=False,
    )

    electrode_names = raw_eeg.ch_names
    length = raw_eeg.__len__()
    sample_rate = raw_eeg.info["sfreq"]
    file_start_time = np.datetime64(raw_eeg.info["meas_date"])

    eeg = raw_eeg.get_data(units="mV")

    return eeg, sample_rate, length, file_start_time, electrode_names, raw_eeg


def get_time_domain_features(
    eeg: np.ndarray, electrode_names: List[str]
) -> pd.DataFrame:
    """
    Extracts time-domain features from EEG data for each electrode.

    Args:
        eeg (np.ndarray): EEG data (channels x samples).
        electrode_names (List[str]): List of electrode names.

    Returns:
        pd.DataFrame: A DataFrame with time-domain features for each electrode.
    """
    features = {}
    for idx, channel in enumerate(eeg):
        diff1 = np.diff(channel)
        diff2 = np.diff(diff1)
        var0 = np.var(channel)
        var1 = np.var(diff1)
        var2 = np.var(diff2)

        features[electrode_names[idx]] = {
            "variance": var0,
            "kurtosis": stats.kurtosis(channel),
            "mobility": np.sqrt(var1 / var0) if var0 > 0 else 0,
            "complexity": (np.sqrt(var2 * var0) / var1) if var1 > 0 else 0,
            "max_amplitude": np.max(np.abs(channel)),
            "median_diff": np.median(np.diff(channel)),
        }
    return pd.DataFrame(features).T


def get_power(
    eeg: np.array, fs: int, win: int = 10, low: float = 0.7, high: int = 40
) -> Union[int, np.array]:
    """
    returns power spectral density (psd),
    using Welch method on the given EEG window
    if one of the channels is flat returns nan as psd

    Args:
        eeg: an eeg data matrix
        fs: sample rate of the data
        win: the window size to use in welch, default = 4 sec
        low: low frequency cutoff, default 1 Hz
        high: high frequency cutoff,  default 80 Hz
    Returns:
        f: frequency array,
        psd: power spectrum density
    """

    f, psd = signal.welch(
        eeg,
        fs,
        window="hann",
        nperseg=fs * win,
        noverlap=fs,
        return_onesided=True,
        average="mean",
    )
    ind = np.intersect1d(np.where(f <= high), np.where(f >= low))
    f = f[ind]
    psd = psd[:, ind]
    return f, psd


def relative_power(psd: np.array) -> np.array:
    """
    calculate the relative power of the signal by dividing it by the total power
    :param psd: power spectrum density
    :return: relative power
    """

    total_power = np.nansum(psd, axis=1)
    relative_power = (psd.T / total_power).T
    assert np.isclose(np.nansum(relative_power, axis=1).mean(), 1)
    return relative_power


def band_ind(f: np.array, low: float, high: float) -> np.array:
    """get the band indexes for f"""
    return np.intersect1d(np.where(f >= low), np.where(f < high))


def power_bands(
    psd: np.array,
    f: np.array,
    electrode_names: list,
    power: str = "relative_power",
    band_dict={"delta_low": [0.7, 3]},
) -> pd.DataFrame:
    """
    split the power spectral density to power bands
    can be calculated as absolute , relative_power, rellog
    :param psd: power spectrum density
    :param f: frequency array
    :param power: 'absolute' , 'relative_power' (default), 'rellog'
    :return: a pandas DataFrame where the rows correspond to electrodes and columns to bands
    """
    assert psd.shape[0] == len(electrode_names)

    if power == "absolute":
        p = psd
    elif power == "relative_power":
        p = relative_power(psd)
    elif power == "relative_log_power":
        psd_adjusted = (
            psd * 10 / np.min(psd + 0.1)
        )  # factor by min result to get only positive values
        p = relative_power(np.log(psd_adjusted))
    else:
        raise Exception("power type {} not recognized".format(power))

    bands = {}

    for k, v in band_dict.items():
        low, high = v
        bands[f"{power}_{k}"] = np.nansum(p[:, band_ind(f, low, high)], axis=1)

    bands = pd.DataFrame(bands, index=electrode_names)
    return bands


def root_total_power(psd: np.array) -> np.array:
    """
    :param psd: power spectrum density
    :return: the root of tha total power of each electrode;
    this is proportional to the standard deviation of the signal
    """
    return np.sqrt(np.nansum(psd, axis=1))


def spectral_moment(psd: np.array, f: np.array) -> np.array:
    """
    :param psd: power spectrum density
    :param f: frequency array
    :return: the first moment of the signal,
    the E(x) : expectancy of the relative power
    """
    rel_pow = relative_power(psd)
    return np.dot(rel_pow, f) / len(f)


def spectral_edge(psd: np.array, f: np.array, edge: float = 0.9) -> list:
    """
    :param psd: power spectrum density
    :param f: frequency array
    :param edge: the proportion of the signal defined as the edge
    :return: the power
    """
    elect_num = psd.shape[0]
    cumsum = np.squeeze(np.nancumsum(psd, axis=1))
    sum_ps = np.nansum(psd, axis=1).reshape(elect_num, 1)
    return [
        0 if y == 0 else f[np.min(np.where((x / y) > edge))]
        for x, y in zip(cumsum, sum_ps)
    ]


def spectral_slope_intercept(psd: np.array, f: np.array):
    """
    performs a linear fit to the log power/frequency plot
    :param psd: power spectrum density
    :param f: frequency array
    :return:
    """
    slope = list()
    intercept = list()
    log_frequency = np.log(f)
    factor = 10 / np.min(psd)
    for i in range(psd.shape[0]):
        a, b, _, _, _ = stats.linregress(log_frequency, np.log(psd[i, :] * factor))
        slope.append(a)
        intercept.append(b)
    return slope, intercept


def spectral_entropy(psd: np.array, f: np.array) -> np.array:
    """
    First the signal's power distribution in the frequency domain is
    normalized as a probability distribution (relative power)
    followed by computation of the entropy of the resulting distributions
    :param psd: power spectrum density
    :param f: frequency array
    :return: the spectral entropy for each signal
    """
    relative_power_all = relative_power(psd)
    return -np.nansum(
        np.multiply(relative_power_all, np.log2(relative_power_all)), axis=1
    ) / np.log2(len(f))


def get_feature_row(eeg, sample_rate, electrode_names, spectral, time_domain):
    """
    Extracts the spectral features from an eeg window, including:
    power bands as relative power and relative log power,
    root total power, spectral moment, spectral entropy,
    spectral edge, spectral slope, spectral intercept

    Args
        eeg: a eeg matrix (window) to use for feature extraction
        sample_rate: the sampling rate of the signal
        electrode_names: the electrode names
        spectral: the spectral feature flag
        time_domain: the time domain flag
    Returns:
        a feature row as a pandas DataFrame with the time_stamp as a DatetimeIndex
    """
    if np.std(eeg) < 1e-10:
        return None

    if spectral:
        f, psd = get_power(eeg, sample_rate, low=0.7, high=25)
        if len(f) == 0:
            return None

        bands = {
            "delta": [0.75, 4],
            "theta": [4.1, 8],
            "alpha": [8.1, 12],
            "beta": [12.1, 16],
            "sigma": [16.1, 25],
        }

        abs_power = power_bands(
            psd,
            f,
            electrode_names=electrode_names,
            power="absolute",
            band_dict=bands,
        )

        relative_power = power_bands(
            psd,
            f,
            electrode_names=electrode_names,
            power="relative_power",
            band_dict=bands,
        )
        relative_log_power = power_bands(
            psd,
            f,
            electrode_names=electrode_names,
            power="relative_log_power",
            band_dict=bands,
        )
        slope, intercept = spectral_slope_intercept(psd, f)
        root_tp = pd.DataFrame(
            {
                "root_total_power": root_total_power(psd),
                "spectral_moment": spectral_moment(psd, f),
                "spectral_entropy": spectral_entropy(psd, f),
                "spectral_edge": spectral_edge(psd, f, edge=0.9),
                "spectral_slope": slope,
                "spectral_intercept": intercept,
            },
            index=electrode_names,
        )
        spectral_features = pd.concat(
            [abs_power, relative_power, relative_log_power, root_tp], axis=1
        )
    else:
        spectral_features = pd.DataFrame(data=[], index=electrode_names)

    if time_domain:
        time_domain = get_time_domain_features(eeg, electrode_names=electrode_names)
    else:
        time_domain = pd.DataFrame(data=[], index=electrode_names)

    features = pd.concat([time_domain, spectral_features], axis=1)
    features = features.unstack().to_frame().sort_index(level=1).T
    features.columns = features.columns.map("_".join)
    if spectral:
        return features.T[0].to_dict(), psd, f
    else:
        return features.T[0].to_dict(), np.nan, np.nan


def process_eeg_and_extract_features(raw, window=30, spectral=True, time_domain=True):
    feature_table = {}
    psds = np.nan
    eeg, sample_rate, length, file_start_time, electrode_names, raw_eeg = (
        eeg_pre_process(
            raw,
        )
    )

    window_points = int(window * sample_rate)
    start = 0
    while start < length:
        win = eeg[:, start : start + window_points]
        start_time = np.timedelta64(int(start / sample_rate), "s")
        if (np.count_nonzero(win) > win.size * 0.90) and win.shape[
            1
        ] >= 10 * sample_rate:
            feature_row, psd, f = get_feature_row(
                win,
                sample_rate,
                electrode_names,
                spectral=spectral,
                time_domain=time_domain,
            )
            if isinstance(feature_row, dict):
                feature_table[file_start_time + start_time] = feature_row
                if psds is np.nan:
                    psds = np.array([psd])
                else:
                    psds = np.append(psds, [psd], axis=0)
        start += window_points

    return pd.DataFrame(feature_table).T, psds, f, raw_eeg
