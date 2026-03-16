"""
Main entry point for processing Dreem EDF files.

Iterates over all subjects defined in subjects_ids.csv, initializes a
DreemProcessor for each, and parallelises per-subject EDF file processing
using multiprocessing.Pool.

Usage:
    python dreem_processor.main.py          # process all subjects
    python dreem_processor.main.py <index>  # process a single subject by index
"""

import os
import sys
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
import logging
import yaml
import pandas as pd
from dreem_processor import DreemProcessor

# Add the parent directory to PYTHONPATH
sys.path.append(str(Path(__file__).resolve().parent.parent))


def process_edf_file(edf_file, output_dirs, processor, processing_config, logger):
    """
    Processes a single EDF file.

    Args:
        edf_file (str): Name of the EDF file.
        output_dirs (dict): Dictionary of output directories.
        processor (DreemProcessor): Instance of the DreemProcessor class.
        processing_config (dict): Configuration dictionary for processing.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        str: Status message indicating success or failure.
    """
    full_path = os.path.join(output_dirs["edf_in"], edf_file)
    print(f"Processing {full_path}")
    file_size = os.path.getsize(full_path)
    if file_size < processing_config["min_file_size"]:
        logger.warning(f"Skipping {edf_file} due to small size")
    else:
        try:
            processor.process_file(full_path, output_dirs, processing_config)
        except Exception as e:
            logger.error(f"Error processing {edf_file}: {e}", exc_info=True)


def process_edf_file_wrapper(args):
    """
    Wrapper function to unpack arguments for multiprocessing.
    """
    return process_edf_file(*args)


if __name__ == "__main__":
    with open(Path("dreem_processing/parameters.yaml"), "r") as file:
        parameters = yaml.safe_load(file)

    data_path = Path(parameters["DATA_PATH"])
    output_path = Path(parameters["OUTPUT_PATH"])

    processing_config = parameters["processing_steps"]

    os.makedirs(output_path / "logs", exist_ok=True)
    # Set up logging configuration
    logging.basicConfig(
        filename=output_path / "logs" / "dreem_processor_errors.log",  # Log file name
        # filemode="a", save as a new file or concat to old file
        level=logging.WARNING,  # Set logging level to ERROR
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    # Redirect warnings to the logging system

    logging.captureWarnings(True)
    logging.info("Running feature extraction and scoring")
    logger = logging.getLogger(__name__)

    # Read all subject info #TODO: I think this table should be in the data base not the code repo
    subject_data = pd.read_csv(data_path.parent / "metadata" / "subjects_ids.csv")

    subject_metadata = pd.read_csv(
        data_path / "20241125_participant_data.csv", index_col="subject_sp_id"
    )

    spids = subject_data["id"].tolist()
    subject_tzs_str = subject_data["tz_str"].tolist()
    sp_ids = subject_data["SPID"].tolist()

    # if an arg is not passed in the command line the script will run all files
    if len(sys.argv) <= 1:
        subjects = list(range(len(subject_data)))
    else:
        subjects = [int(sys.argv[1])]

    for i in tqdm(subjects):
        timezone_str = subject_tzs_str[i]
        spid = sp_ids[i]
        subject_age_at_registration = float(
            subject_metadata.loc[spid, "age_at_registration_years"]
        )
        registration_year = float(subject_metadata.loc[spid, "registration_year"])
        male = 1 if subject_metadata.loc[spid, "sex"].lower() == "male" else 0

        print(sp_ids[i])

        base_path = output_path / str(spid)

        # Initialize processor and process files
        processor = DreemProcessor(
            spid,
            timezone_str,
            spid,
            subject_age_at_registration,
            registration_year,
            male,
            logger,
            processing_config,
        )
        output_dirs = processor.setup_directories(base_path, data_path)

        # Process all EDF files
        edf_files = list(
            filter(
                lambda f: f.endswith(".edf") and f.startswith("dreem_eeg_"),
                os.listdir(output_dirs["edf_in"]),
            )
        )

        # skip un-synchronized subjects
        if len(edf_files) == 0:
            continue

        print(f"Processing subject {spid}")
        print(f"Found {len(edf_files)} files to process")

        # Prepare arguments for multiprocessing
        edf_file_args = [
            (edf_file, output_dirs, processor, processing_config, logger)
            for edf_file in sorted(edf_files, reverse=True)
        ]

        # Parallelize the processing of EDF files
        max_processes = processing_config["max_processes"]  # Number of processes to use
        with Pool(processes=max_processes) as pool:
            pool.map(process_edf_file_wrapper, edf_file_args)
