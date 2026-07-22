"""Model A vs Model B disagreement resolution study (Roadmap follow-up).
When Model A's storm probability and Model B's Dst forecast disagree at +6h
about whether a storm is coming, which one tends to be right? Real inference
on real held-out data, not a guess."""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch

DATA = 'D:/myprojects/magnetice_storm_pred/data'
DEVICE = 'cpu'
STORM_THRESHOLD = -30.0

# ---- Parse OMNI2 (corrected columns) ----
OMNI_COLS = {'year': 0, 'doy': 1, 'hour': 2, 'Bt': 9, 'By': 15, 'Bz': 16,
             'density': 23, 'speed': 24, 'pressure': 28, 'Kp': 38, 'Dst': 40, 'f107': 50}
OMNI_FILL = {'Bt': 999.9, 'By': 999.9, 'Bz': 999.9, 'density': 999.9, 'speed': 9999.0,
             'pressure': 99.99, 'Kp': 99, 'Dst': 99999.0, 'f107': 999.9}
rows = []
with open(f'{DATA}/omni2_all_years.dat.txt', encoding='utf-8', errors='replace') as f:
    for line in f:
        toks = line.split()
        if len(toks) <= max(OMNI_COLS.values()):
            continue
        rows.append({k: float(toks[i]) for k, i in OMNI_COLS.items()})
df = pd.DataFrame(rows)
df['time'] = (pd.to_datetime(df['year'].astype(int).astype(str), format='%Y', utc=True)
    + pd.to_timedelta(df['doy'].astype(int) - 1, unit='D') + pd.to_timedelta(df['hour'].astype(int), unit='h'))
for col, fill in OMNI_FILL.items():
    df.loc[df[col] == fill, col] = np.nan
df['Kp'] = df['Kp'] / 10
df = df.set_index('time').sort_index()

d = df.copy()
d['Bz_neg'] = d['Bz'].clip(upper=0).abs()
d['VBs'] = d['speed'] * d['Bz_neg'] / 1000
d['dp_dt'] = d['pressure'].diff().fillna(0)
d['dDst_dt'] = d['Dst'].diff().fillna(0)
d['hour_sin'] = np.sin(2 * np.pi * d.index.hour / 24)
d['hour_cos'] = np.cos(2 * np.pi * d.index.hour / 24)
d['Bz_3h'] = d['Bz'].rolling(3).mean().fillna(d['Bz'])
d['VBs_6h'] = d['VBs'].rolling(6).mean().fillna(d['VBs'])
d['speed_3h'] = d['speed'].rolling(3).mean().fillna(d['speed'])
d = d.dropna()
print(f'{len(d)} rows after feature engineering')

FEATURE_COLS_B = ['Bz', 'Bt', 'By', 'speed', 'density', 'pressure', 'Bz_neg', 'VBs', 'dp_dt',
                  'dDst_dt', 'hour_sin', 'hour_cos', 'Bz_3h', 'VBs_6h', 'speed_3h', 'Dst', 'Kp']
FEATURE_COLS_A = ['Bz', 'Bt', 'By', 'speed', 'density', 'pressure', 'Bz_neg', 'VBs',
                  'dp_dt', 'hour_sin', 'hour_cos', 'Bz_3h', 'VBs_6h', 'speed_3h']

class StormLSTM(torch.nn.Module):
    def __init__(self, input_size, hidden=128, layers=2, dropout=0.2, n_outputs=3):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size, hidden, layers, batch_first=True, dropout=dropout)
        self.attn = torch.nn.Linear(hidden, 1)
        self.head = torch.nn.Sequential(torch.nn.Linear(hidden, 64), torch.nn.ReLU(),
                                         torch.nn.Dropout(dropout), torch.nn.Linear(64, n_outputs))
    def forward(self, x):
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (w * out).sum(dim=1)
        return self.head(ctx)

VBS_MODERATE, VBS_INTENSE, BZ_MODERATE, BZ_INTENSE = 1.0, 3.0, -8.0, -15.0
def get_regime(vbs_6h, bz_3h):
    if vbs_6h >= VBS_INTENSE or bz_3h <= BZ_INTENSE: return 'intense'
    if vbs_6h >= VBS_MODERATE or bz_3h <= BZ_MODERATE: return 'moderate'
    return 'quiet'

# ---- Model B: plain LSTM (storm_model.pt) ----
ckpt_b = torch.load(f'{DATA}/storm_model.pt', map_location=DEVICE, weights_only=False)
model_b = StormLSTM(len(FEATURE_COLS_B), n_outputs=3).to(DEVICE)
model_b.load_state_dict(ckpt_b['model_state'])
model_b.eval()
scaler_Xb, scaler_yb = ckpt_b['scaler_X'], ckpt_b['scaler_y']

# ---- Model A: classifier (model_a_classifier.pt) ----
ckpt_a = torch.load(f'{DATA}/model_a_classifier.pt', map_location=DEVICE, weights_only=False)
models_a = {r: StormLSTM(len(FEATURE_COLS_A), n_outputs=3).to(DEVICE) for r in ['quiet', 'moderate', 'intense']}
for r, sd in ckpt_a['model_states'].items():
    models_a[r].load_state_dict(sd)
    models_a[r].eval()
model_a_threshold = ckpt_a.get('threshold', -50.0)
scaler_Xa = ckpt_a['scaler_X']

LOOKBACK = 24
Xb_all, Xa_all = d[FEATURE_COLS_B].values, d[FEATURE_COLS_A].values
dst_vals = d['Dst'].values
n = len(d)
split_idx = int(n * 0.8)
max_h = 6

print(f'Test period: {d.index[split_idx]} to {d.index[-1]}')

# Batched inference, stride 2 to keep runtime reasonable
b_windows, a_windows_by_regime, meta = [], {'quiet': [], 'moderate': [], 'intense': []}, []
regime_idx_map = {'quiet': [], 'moderate': [], 'intense': []}
idxs = list(range(split_idx, n - LOOKBACK - max_h, 2))
for j, i in enumerate(idxs):
    b_windows.append(Xb_all[i:i + LOOKBACK])
    win_a = Xa_all[i:i + LOOKBACK]
    vbs_6h = win_a[-6:, FEATURE_COLS_A.index('VBs')].mean()
    bz_3h = win_a[-3:, FEATURE_COLS_A.index('Bz')].mean()
    regime = get_regime(vbs_6h, bz_3h)
    a_windows_by_regime[regime].append(win_a)
    regime_idx_map[regime].append(j)
    meta.append(dst_vals[i + LOOKBACK - 1 + 6])  # actual Dst at +6h

# Model B inference
Xb = np.stack(b_windows)
Xb_scaled = scaler_Xb.transform(Xb.reshape(-1, len(FEATURE_COLS_B))).reshape(Xb.shape)
with torch.no_grad():
    pred_b = model_b(torch.FloatTensor(Xb_scaled)).numpy()
pred_b = scaler_yb.inverse_transform(pred_b)[:, 2]  # +6h column (index 2 of [1,3,6])

# Model A inference (per regime)
prob_a_all = np.zeros(len(idxs))
for regime in ['quiet', 'moderate', 'intense']:
    if not a_windows_by_regime[regime]:
        continue
    Xa = np.stack(a_windows_by_regime[regime])
    Xa_scaled = scaler_Xa.transform(Xa.reshape(-1, len(FEATURE_COLS_A))).reshape(Xa.shape)
    with torch.no_grad():
        logits = models_a[regime](torch.FloatTensor(Xa_scaled))
        probs = torch.sigmoid(logits)[:, 0].numpy()  # +6h column
    for j_local, j_global in enumerate(regime_idx_map[regime]):
        prob_a_all[j_global] = probs[j_local]

actual_dst = np.array(meta)
b_says_storm = pred_b <= STORM_THRESHOLD
a_says_storm = prob_a_all >= 0.5
actual_storm = actual_dst <= STORM_THRESHOLD

agree = b_says_storm == a_says_storm
disagree = ~agree
print(f'\nTotal samples: {len(idxs)}')
print(f'Agree: {agree.sum()} ({agree.mean()*100:.1f}%)')
print(f'Disagree: {disagree.sum()} ({disagree.mean()*100:.1f}%)')

if disagree.sum() > 0:
    b_correct_on_disagree = (b_says_storm[disagree] == actual_storm[disagree])
    a_correct_on_disagree = (a_says_storm[disagree] == actual_storm[disagree])
    print(f'\nOn disagreement cases (n={disagree.sum()}):')
    print(f'  Model B correct: {b_correct_on_disagree.sum()} ({b_correct_on_disagree.mean()*100:.1f}%)')
    print(f'  Model A correct: {a_correct_on_disagree.sum()} ({a_correct_on_disagree.mean()*100:.1f}%)')

    # Breakdown: which direction of disagreement
    b_storm_a_not = disagree & b_says_storm & ~a_says_storm
    a_storm_b_not = disagree & a_says_storm & ~b_says_storm
    print(f'\n  "B says storm, A says quiet" cases: {b_storm_a_not.sum()}')
    if b_storm_a_not.sum() > 0:
        print(f'    Actual storm rate: {actual_storm[b_storm_a_not].mean()*100:.1f}% '
              f'(B was "right to worry" this often)')
    print(f'  "A says storm, B says quiet" cases: {a_storm_b_not.sum()}')
    if a_storm_b_not.sum() > 0:
        print(f'    Actual storm rate: {actual_storm[a_storm_b_not].mean()*100:.1f}% '
              f'(A was "right to worry" this often)')
