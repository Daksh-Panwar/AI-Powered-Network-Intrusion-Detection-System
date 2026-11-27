import streamlit as st
import pandas as pd, numpy as np, joblib
import torch, torch.nn as nn
import plotly.express as px

st.set_page_config(page_title="AI NIDS", layout="wide")
st.title("🛡️ AI-Powered Network Intrusion Detection System")
st.caption("Hybrid IDS: XGBoost (known attacks) + Autoencoder (unknown / anomaly)")


class AE(nn.Module):
    def __init__(self, d=78):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 48), nn.ReLU(),
                                 nn.Linear(48, 24), nn.ReLU(),
                                 nn.Linear(24, 12))
        self.dec = nn.Sequential(nn.Linear(12, 24), nn.ReLU(),
                                 nn.Linear(24, 48), nn.ReLU(),
                                 nn.Linear(48, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _xgb():
    import xgboost as xgb
    m = xgb.XGBClassifier()
    m.load_model('nids_xgb.json')
    return m


@st.cache_resource
def load():
    ae = AE()
    ae.load_state_dict(torch.load('ae.pt', map_location='cpu'))
    ae.eval()
    return (_xgb(),
            joblib.load('scaler.pkl'),
            joblib.load('label_encoder.pkl'),
            ae,
            joblib.load('ae_threshold.pkl'))


model, scaler, le, ae, thr = load()

SEVERITY = {
    'BENIGN': 'None', 'Suspicious (Unknown)': 'Review',
    'PortScan': 'Medium', 'Bot': 'High', 'DDoS': 'Critical',
    'DoS Hulk': 'Critical', 'DoS GoldenEye': 'High', 'DoS slowloris': 'High',
    'DoS Slowhttptest': 'High', 'FTP-Patator': 'Medium', 'SSH-Patator': 'Medium',
    'Heartbleed': 'Critical', 'Infiltration': 'Critical',
    'Web Attack - Brute Force': 'High', 'Web Attack - Sql Injection': 'Critical',
    'Web Attack - XSS': 'High',
}

file = st.file_uploader("Network flows CSV upload kar", type='csv')

if file:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna()
    if 'Label' in df.columns:
        df = df.drop(columns=['Label'])
    df = df.reset_index(drop=True)

    X = scaler.transform(df)

    # 1) Supervised prediction (known attacks)
    pred = le.inverse_transform(model.predict(X))

    # 2) Autoencoder anomaly score (unknown attacks)
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32)
        err = ((ae(xt) - xt) ** 2).mean(dim=1).numpy()

    pred = np.where((pred == 'BENIGN') & (err > thr), 'Suspicious (Unknown)', pred)

    df['Prediction'] = pred
    df['Anomaly Score'] = err.round(4)
    df['Severity'] = df['Prediction'].map(SEVERITY).fillna('Review')

    total = len(df)
    known = int((~df['Prediction'].isin(['BENIGN', 'Suspicious (Unknown)'])).sum())
    suspicious = int((df['Prediction'] == 'Suspicious (Unknown)').sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Flows", f"{total:,}")
    c2.metric("Known Attacks", f"{known:,}")
    c3.metric("Suspicious (Unknown)", f"{suspicious:,}")
    c4.metric("Attack %", f"{known / total * 100:.2f}%")

    left, right = st.columns(2)
    counts = df['Prediction'].value_counts().reset_index()
    counts.columns = ['Type', 'Count']
    left.plotly_chart(px.pie(counts, names='Type', values='Count',
                             title='Traffic Distribution', hole=0.4),
                      use_container_width=True)

    atk = counts[counts['Type'] != 'BENIGN']
    if len(atk):
        right.plotly_chart(px.bar(atk, x='Type', y='Count', title='Attack Types'),
                           use_container_width=True)

    st.subheader("🚨 Recent Alerts")
    sev_filter = st.multiselect(
        "Severity filter",
        ['Critical', 'High', 'Medium', 'Review'],
        default=['Critical', 'High', 'Medium', 'Review'])

    cols = ['Prediction', 'Severity', 'Anomaly Score']
    for c in ['Destination Port', 'Flow Duration']:
        if c in df.columns:
            cols.append(c)

    alerts = df[(df['Prediction'] != 'BENIGN') & (df['Severity'].isin(sev_filter))][cols]
    st.dataframe(alerts.head(200), use_container_width=True)

    st.download_button("Alerts CSV download",
                       alerts.to_csv(index=False).encode(),
                       "alerts.csv", "text/csv")

    st.info("'Suspicious (Unknown)' means the supervised model classified the flow as BENIGN, "
        "but the Autoencoder found it unlike normal traffic. This is not a confirmed attack; "
        "it is flagged for analyst review.")
