import os
import json
import requests
import numpy as np
import torch
import mne

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

# =========================================================
# DIRECTORY CONFIG
# =========================================================

RAW_DIR = "justincase/data/eeg/raw"

PROCESSED_DIR = (
    "justincase/data/eeg/processed"
)

SPLIT_DIR = (
    "justincase/data/eeg/splits"
)

# =========================================================
# EEG DATASET CONFIG
# =========================================================

EEG_RUNS = [

    3,
    4,

    7,
    8,

    11,
    12
]

BASE_URL = (
    "https://physionet.org/files/"
    "eegmmidb/1.0.0"
)

# =========================================================
# CREATE DIRECTORIES
# =========================================================

os.makedirs(RAW_DIR, exist_ok=True)

os.makedirs(PROCESSED_DIR, exist_ok=True)

os.makedirs(SPLIT_DIR, exist_ok=True)

# =========================================================
# DOWNLOAD EEG DATASET
# =========================================================

def download_eeg_dataset(
    subjects=range(1, 11)
):

    print("\nDownloading EEGMMIDB...\n")

    for subject in subjects:

        subject_folder = (
            f"S{subject:03d}"
        )

        save_subject_path = os.path.join(
            RAW_DIR,
            subject_folder
        )

        os.makedirs(
            save_subject_path,
            exist_ok=True
        )

        for run in EEG_RUNS:

            filename = (
                f"S{subject:03d}R{run:02d}.edf"
            )

            url = (
                f"{BASE_URL}/"
                f"{subject_folder}/"
                f"{filename}"
            )

            save_path = os.path.join(
                save_subject_path,
                filename
            )

            if os.path.exists(save_path):

                print(
                    f"Skipping {filename}"
                )

                continue

            print(
                f"Downloading {filename}"
            )

            try:

                response = requests.get(
                    url,
                    timeout=60
                )

                if response.status_code == 200:

                    with open(
                        save_path,
                        "wb"
                    ) as f:

                        f.write(
                            response.content
                        )

                    print(
                        f"Saved {filename}"
                    )

                else:

                    print(
                        f"Failed {filename}"
                    )

            except Exception as e:

                print(
                    f"ERROR {filename}: {e}"
                )

# =========================================================
# LOAD EDF FILE
# =========================================================

def load_edf_file(file_path):

    raw = mne.io.read_raw_edf(

        file_path,

        preload=True,

        verbose=False
    )

    # -----------------------------------------------------
    # FILTERING
    # -----------------------------------------------------

    raw.filter(

        l_freq=1.0,

        h_freq=40.0,

        verbose=False
    )

    raw.notch_filter(

        freqs=60,

        verbose=False
    )

    data = raw.get_data()

    # -----------------------------------------------------
    # NORMALIZATION
    # -----------------------------------------------------

    mean = np.mean(
        data,
        axis=1,
        keepdims=True
    )

    std = np.std(
        data,
        axis=1,
        keepdims=True
    )

    data = (
        data - mean
    ) / (std + 1e-6)

    return raw, data

# =========================================================
# WINDOWING
# =========================================================

def create_windows(

    data,

    window_size=256,

    step_size=128
):

    windows = []

    total_time = data.shape[1]

    for start in range(

        0,

        total_time - window_size,

        step_size
    ):

        end = start + window_size

        window = data[:, start:end]

        windows.append(window)

    return np.array(
        windows,
        dtype=np.float32
    )

# =========================================================
# LABEL EXTRACTION
# =========================================================

def extract_event_labels(raw):

    events, _ = mne.events_from_annotations(
        raw,
        verbose=False
    )

    labels = []

    for e in events:

        event_id = e[2]

        if event_id == 1:

            labels.append(0)

        elif event_id == 2:

            labels.append(1)

        else:

            labels.append(2)

    return labels

# =========================================================
# LOAD SUBJECT RAW DATA
# =========================================================

# =========================================================
# LOAD SUBJECT RAW DATA
# =========================================================

def load_subject_raw(

    subject_id,

    window_size=256,

    step_size=128
):

    subject_path = os.path.join(

        RAW_DIR,

        f"S{subject_id:03d}"
    )

    X = []

    y = []

    if not os.path.exists(subject_path):

        raise FileNotFoundError(
            f"Missing subject {subject_path}"
        )

    for root, _, files in os.walk(subject_path):

        for file in files:

            if file.endswith(".edf"):

                file_path = os.path.join(
                    root,
                    file
                )

                print(
                    f"Processing {file_path}"
                )

                try:

                    # =====================================
                    # LOAD EEG
                    # =====================================

                    raw, data = load_edf_file(
                        file_path
                    )

                    # =====================================
                    # EXTRACT EVENTS
                    # =====================================

                    events, _ = mne.events_from_annotations(
                        raw,
                        verbose=False
                    )

                    # =====================================
                    # WINDOWING
                    # =====================================

                    total_time = data.shape[1]

                    for start in range(

                        0,

                        total_time - window_size,

                        step_size
                    ):

                        end = start + window_size

                        window = data[:, start:end]

                        # ---------------------------------
                        # WINDOW CENTER
                        # ---------------------------------

                        center = (
                            start + window_size // 2
                        )

                        assigned_label = None

                        # ---------------------------------
                        # MATCH WINDOW TO EVENT
                        # ---------------------------------

                        for e in events:

                            event_sample = e[0]

                            event_id = e[2]

                            if abs(center - event_sample) < window_size:

                                if event_id == 1:

                                    assigned_label = 0

                                elif event_id == 2:

                                    assigned_label = 1

                                else:

                                    assigned_label = 2

                                break

                        # ---------------------------------
                        # KEEP ONLY LABELED WINDOWS
                        # ---------------------------------

                        if assigned_label is not None:

                            X.append(window)

                            y.append(assigned_label)

                except Exception as e:

                    print(
                        f"ERROR {file}: {e}"
                    )

    X = np.array(
        X,
        dtype=np.float32
    )

    y = np.array(
        y,
        dtype=np.int64
    )

    # =====================================
    # DEBUG LABEL DISTRIBUTION
    # =====================================

    print(f"\nSubject-{subject_id}")

    print(
        np.unique(
            y,
            return_counts=True
        )
    )

    return X, y

# =========================================================
# PREPROCESS + CACHE SUBJECT
# =========================================================

def preprocess_subject(subject_id):

    print(
        f"\nPreprocessing Subject "
        f"{subject_id}"
    )

    X, y = load_subject_raw(subject_id)

    x_path = os.path.join(

        PROCESSED_DIR,

        f"subject_{subject_id}_X.npy"
    )

    y_path = os.path.join(

        PROCESSED_DIR,

        f"subject_{subject_id}_y.npy"
    )

    np.save(x_path, X)

    np.save(y_path, y)

    print(
        f"Saved cached tensors "
        f"for Subject-{subject_id}"
    )

# =========================================================
# PREPROCESS ALL SUBJECTS
# =========================================================

def preprocess_all_subjects(

    subjects=range(1, 11)
):

    for subject_id in subjects:

        preprocess_subject(
            subject_id
        )

# =========================================================
# LOAD CACHED SUBJECT
# =========================================================

def load_processed_subject(subject_id):

    x_path = os.path.join(

        PROCESSED_DIR,

        f"subject_{subject_id}_X.npy"
    )

    y_path = os.path.join(

        PROCESSED_DIR,

        f"subject_{subject_id}_y.npy"
    )

    if not os.path.exists(x_path):

        raise FileNotFoundError(

            f"Missing processed tensors "
            f"for subject {subject_id}"
        )

    X = np.load(x_path)

    y = np.load(y_path)

    return X, y

# =========================================================
# CREATE TRAIN/TEST SPLITS
# =========================================================

def create_subject_splits(

    train_subjects=[1,2,3,4,5,6,7,8],

    test_subjects=[9,10]
):

    split_data = {

        "train_subjects":
            train_subjects,

        "test_subjects":
            test_subjects
    }

    split_path = os.path.join(

        SPLIT_DIR,

        "subject_splits.json"
    )

    with open(split_path, "w") as f:

        json.dump(
            split_data,
            f,
            indent=4
        )

    print(
        f"Saved split file: "
        f"{split_path}"
    )

# =========================================================
# LOAD SPLITS
# =========================================================

def load_subject_splits():

    split_path = os.path.join(

        SPLIT_DIR,

        "subject_splits.json"
    )

    with open(split_path, "r") as f:

        return json.load(f)

# =========================================================
# BUILD CLIENT LOADER
# =========================================================

def build_client_loader(

    subject_id,

    batch_size=32
):

    X, y = load_processed_subject(
        subject_id
    )
    print(f"\nSubject-{subject_id} Label Distribution")

    print(
        np.unique(y, return_counts=True)
    )

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.long
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=True
    )

    return loader

# =========================================================
# BUILD FEDERATED LOADERS
# =========================================================

def build_federated_loaders(

    num_clients,

    batch_size=32
):

    splits = load_subject_splits()

    train_subjects = splits[
        "train_subjects"
    ]

    loaders = []

    for i in range(num_clients):

        subject_id = train_subjects[i]

        print(
            f"Loading Subject-{subject_id}"
        )

        loader = build_client_loader(

            subject_id,

            batch_size
        )

        loaders.append(loader)

    return loaders

# =========================================================
# BUILD TEST LOADER
# =========================================================

def build_test_loader(

    batch_size=32
):

    splits = load_subject_splits()

    test_subjects = splits[
        "test_subjects"
    ]

    X_all = []

    y_all = []

    for subject_id in test_subjects:

        X, y = load_processed_subject(
            subject_id
        )

        X_all.append(X)

        y_all.append(y)

    X_all = np.concatenate(X_all)

    y_all = np.concatenate(y_all)

    X_tensor = torch.tensor(
        X_all,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_all,
        dtype=torch.long
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    return DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=False
    )

# =========================================================
# REALTIME EEG STREAM SIMULATION
# =========================================================

def stream_subject_windows(

    subject_id,

    delay=0.1
):

    X, y = load_processed_subject(
        subject_id
    )

    for window, label in zip(X, y):

        yield window, label