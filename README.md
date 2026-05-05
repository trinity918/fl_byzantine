# fl_byzantine

##  How to Run


### 🔧 1. Install Dependencies

```bash
pip install -r justincase/requirements.txt
```

---

### ▶️ 2. Run Simulation Mode (Single Process)

```bash
python justincase/demo.py
```

This will:

* Run federated learning for multiple rounds
* Simulate Byzantine attacks
* Apply Krum + CKKS aggregation
* Save results in `justincase/results/`

---

### 🌐 3. Run Networked Mode (Distributed Simulation)

#### Step 1 — Start Server

```bash
python -m justincase.network.server_node
```

---

#### Step 2 — Start Clients (in separate terminals)

```bash
python -m justincase.network.client_node 0
python -m justincase.network.client_node 1
python -m justincase.network.client_node 2
python -m justincase.network.client_node 3
```

Make sure:

* Number of clients ≥ required threshold
* Krum condition holds: `n > 2f + 2`


Current Limitations

* No real distributed deployment (single machine sockets)
* EEG pipeline not integrated into training
* Krum operates on plaintext updates (not encrypted domain)
* Sequential client training (not parallelized)
* No unit tests or CI/CD


This system can be used to study:

* Effect of Byzantine attacks on FL
* Robust aggregation methods
* Overhead of homomorphic encryption
* Trade-offs between security and performance


