# AI-Powered Network Intrusion Detection System

A hybrid IDS that combines **XGBoost** (known attacks) with an **Autoencoder** (unknown attacks), trained on the **CIC-IDS2017** dataset (2.5M flows after cleaning, 78 features, 15 classes).

## How it works
- **Supervised:** class-weighted XGBoost classifies flows into BENIGN or 14 attack types.
- **Unsupervised:** an Autoencoder (78→48→24→12→...→78) is trained on BENIGN traffic only. High reconstruction error means the flow is anomalous.
- **Hybrid:** if XGBoost says BENIGN but the Autoencoder flags the flow, it is labeled `Suspicious (Unknown)` for analyst review.

## Results
| Model | Accuracy | Macro F1 | Macro Recall |
|---|---|---|---|
| Random Forest | 99.87% | 0.86 | 0.83 |
| XGBoost (default) | 99.21% | 0.60 | 0.60 |
| **XGBoost (weighted)** | **99.87%** | **0.90** | **0.95** |

- Autoencoder: ROC-AUC **0.90**
- Zero-day test (DoS Hulk held out of training): the supervised model missed **62%** of the flows, and the Autoencoder caught **85%**.
- Raising the threshold from the 95th to the 99th percentile cut false alarms by about 80% (20,535 → 4,019).

## Dashboard (Streamlit)
Upload a flow CSV to get a per-flow prediction, anomaly score, severity filter and alerts CSV export.

## Limitations
- Very few test samples for Heartbleed, SQL Injection and Infiltration.
- XSS and Brute Force look alike at flow level.
- The Autoencoder misses low-volume attacks (PortScan, Bot).
- Offline CSV analysis only, not real-time capture.

## Tech stack
Python, scikit-learn, XGBoost, PyTorch, Pandas, Streamlit
