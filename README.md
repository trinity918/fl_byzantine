# Federated Learning with Byzantine Robustness and Privacy for EEG

## Overview

This repository implements a research-grade federated learning (FL) framework for EEG data, focusing on robustness against Byzantine attacks and privacy via homomorphic encryption. The system supports both simulation and networked modes, robust aggregation (Krum), CKKS encryption (via TenSEAL), and a real-time dashboard for monitoring.

**Key Features:**
- **Federated Learning for EEG:** Distributed training on EEG datasets, simulating real-world privacy and data locality constraints.
- **Byzantine Attacks:** Simulates adversarial clients that send malicious updates to corrupt global model training.
- **CKKS Encryption:** Homomorphic encryption (CKKS scheme) for privacy-preserving aggregation of model updates.
- **RSA-FL:** Optionally supports RSA-based secure aggregation.
- **Krum Aggregation:** Robust aggregation algorithm to defend against Byzantine clients.
- **Dashboard:** Real-time Streamlit dashboard visualizing training metrics, system performance, and attack impact.
- **Modular Architecture:** Clean separation of client, server, crypto, attacks, and data utilities.

---

## Architecture Overview

- **Server Node:** Orchestrates FL rounds, aggregates encrypted updates, applies Krum, and manages global model.
- **Client Nodes:** Train local models on private EEG data, encrypt updates, and communicate with the server.
- **Byzantine Attack Module:** Simulates various attack strategies (label flipping, random noise, etc.).
- **Crypto Module:** Implements CKKS (via TenSEAL) and RSA encryption for secure aggregation.
- **Data Utilities:** Download, preprocess, and split EEG datasets for FL.
- **Dashboard:** Monitors metrics (accuracy, F1, timing, etc.) in real time from `metrics.json`.

---

## Dataset Explanation

- **EEG Dataset:** Uses the [PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)](https://physionet.org/content/eegmmidb/1.0.0/).
- **Folder Structure:**
  ```
  justincase/data/eeg/raw/         # Raw EDF files (downloaded)
  justincase/data/eeg/processed/   # Preprocessed numpy arrays
  justincase/data/eeg/splits/      # Train/test splits (JSON)
  ```
- **Download Utility:** Provided in [`justincase/data_utils.py`](justincase/data_utils.py:1).

---

## How the Pipeline Works

1. **Data Preparation:** Download and preprocess EEG data into train/test splits.
2. **Federated Simulation:** Clients train locally, encrypt updates, and send to server.
3. **Byzantine Simulation:** Some clients act maliciously to test robustness.
4. **Aggregation:** Server uses Krum (optionally with CKKS/RSA) to aggregate updates.
5. **Metrics Logging:** Training metrics are saved to `justincase/results/metrics.json`.
6. **Dashboard:** Streamlit dashboard visualizes metrics in real time.

---

## Dataset Setup

### 1. Download EEG Dataset

- **Automatic Download:**
  ```bash
  python -m justincase.data_utils
  ```
  This will download and preprocess the EEGMMIDB dataset into the correct folders.

- **Manual Placement:**
  - Place raw EDF files in: `justincase/data/eeg/raw/SXXX/`
  - Preprocessed files will be saved in: `justincase/data/eeg/processed/`
  - Splits in: `justincase/data/eeg/splits/subject_splits.json`

### 2. Folder Structure

```
justincase/data/eeg/raw/S001/S001R03.edf
justincase/data/eeg/processed/subject_1_X.npy
justincase/data/eeg/splits/subject_splits.json
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/trinity918/fl_byzantine.git
cd fl_byzantine
```

### 2. Create Two Virtual Environments

#### Why Two Environments?

- **Training/Server/Client:** Requires scientific, ML, and crypto libraries (PyTorch, TenSEAL, etc.).
- **Dashboard/Streamlit:** Requires only dashboard and plotting libraries (Streamlit, Plotly, etc.).
- **Separation ensures reproducibility, avoids dependency conflicts, and keeps environments minimal.**

#### a) Training/Server/Client Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

#### b) Dashboard/Streamlit Environment

```bash
python -m venv dashboard_env
source dashboard_env/bin/activate  # On Windows: dashboard_env\Scripts\activate
pip install -r dashboard-requirements.txt
```

---

## Running the Project

### 1. Prepare the Dataset

If not already done:
```bash
python -m justincase.data_utils
```

### 2. Start the Federated Learning System

**Open three terminals:**

#### TERMINAL 1: Start the Server Node

```bash
source venv/bin/activate  # Or venv\Scripts\activate on Windows
python -m justincase.network.server_node
```

#### TERMINAL 2: Start the Network Simulation

```bash
source venv/bin/activate  # Or venv\Scripts\activate on Windows
python -m justincase.network_simulation
```

#### TERMINAL 3: Start the Dashboard

```bash
source dashboard_env/bin/activate  # Or dashboard_env\Scripts\activate on Windows
streamlit run justincase/dashboard.py
```

- The dashboard will be available at: [http://localhost:8501](http://localhost:8501)
- If `metrics.json` is missing, the dashboard will show an error and wait for the server to generate it.
- All training metrics and plots are saved in `justincase/results/`.

---

## Expected Outputs

- **metrics.json:** Training metrics (accuracy, F1, timing, etc.) saved after each round.
- **Plots:** PNG images in `justincase/results/`.
- **Dashboard:** Real-time visualization of training progress, system performance, and attack impact.

---

## Project Structure

```
justincase/
    attacks.py
    byzantine.py
    checkpoint_utils.py
    client.py
    config.py
    crypto.py
    dashboard.py
    data_utils.py
    demo.py
    detector.py
    evaluator.py
    metrics.py
    model.py
    network_simulation.py
    requirements.txt
    server.py
    simulation.py
    streaming.py
    data/
        eeg/
            raw/
            processed/
            splits/
    network/
        server_node.py
        client_node.py
        protocol.py
        __init__.py
    results/
        metrics.json
        *.png
```

---

## Reproducibility & Best Practices

- Use the provided requirements files for deterministic environments.
- Always activate the correct virtual environment before running scripts.
- The dashboard is robust to missing/empty metrics files.
- All results are saved in `justincase/results/`.

---

## Citation

If you use this codebase for research, please cite the original repository and relevant papers.

---

## License

This project is licensed under the MIT License.
