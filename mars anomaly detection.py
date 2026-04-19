import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from astropy.io import fits
import os

# ── 1. Load all files ──────────────────────────────────────
data_path = r"C:\Users\hp\Downloads\emm_large_archive\emm\data\emr\l3atm\2021\06"

all_records = []
files = [f for f in os.listdir(data_path) if f.endswith('.fits')]

for fname in files:
    fpath = os.path.join(data_path, fname)
    try:
        with fits.open(fpath) as hdul:
            t = hdul[1].data
            for row in t:
                if row['target_type_num'] == 3:
                    all_records.append({
                        'utc':         row['utc'],
                        'latitude':    row['latitude'],
                        'longitude':   row['longitude'],
                        'tsurf':       row['tsurf'],
                        'taudust':     row['taudust'],
                        'tauice':      row['tauice'],
                        'pres0':       row['pres0'],
                        'zh2o':        row['zh2o'],
                        'dustuncert':  row['dustuncert'],
                        'sc_altitude': row['sc_altitude'],
                    })
    except Exception as e:
        print(f"Skipped {fname}: {e}")

df = pd.DataFrame(all_records)

# ── 2. Clean ───────────────────────────────────────────────
features = ['tsurf', 'taudust', 'tauice', 'pres0', 'zh2o',
            'latitude', 'longitude', 'sc_altitude']

df_clean = df[features].replace(0, np.nan).dropna()
print(f"Clean dataset: {df_clean.shape}")

# ── 3. Anomaly Detection ───────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean)

iso = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
df_clean = df_clean.copy()
df_clean['anomaly'] = iso.fit_predict(X_scaled)
df_clean['label'] = df_clean['anomaly'].map({1: 'Normal', -1: 'Anomaly'})

normal  = (df_clean['anomaly'] ==  1).sum()
anomaly = (df_clean['anomaly'] == -1).sum()
print(f"\n=== RESULTS ===")
print(f"Normal:   {normal}")
print(f"Anomaly:  {anomaly}")
print(f"Anomaly rate: {anomaly/len(df_clean)*100:.1f}%")

# ── 4. Plot 1 — Feature Distributions ─────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Emirates Mars Mission — Hope Probe\nAtmospheric Data Distributions (June 2021)',
             fontsize=13, fontweight='bold')

colors = ['#FF6B35','#E63946','#457B9D','#2D6A4F',
          '#E9C46A','#F4A261','#264653','#A8DADC']

for feat, ax, c in zip(features, axes.flatten(), colors):
    ax.hist(df_clean[feat], bins=50, color=c, alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.set_title(feat, fontweight='bold', fontsize=10)
    ax.set_xlabel('Value', fontsize=8)
    ax.set_ylabel('Count', fontsize=8)

plt.tight_layout()
plt.savefig('mars_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 1 saved!")

# ── 5. Plot 2 — Anomaly Map ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Hope Probe — Anomaly Detection Results\n(Red = Anomalous Atmospheric Events)',
             fontsize=13, fontweight='bold')

cmap = {'Normal': '#457B9D', 'Anomaly': '#E63946'}

for lbl, col in cmap.items():
    m = df_clean['label'] == lbl
    axes[0].scatter(df_clean[m]['longitude'], df_clean[m]['latitude'],
                    c=col, label=lbl, alpha=0.5, s=6)

axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].set_title('Anomalies on Mars — Geographic Distribution')
axes[0].legend(markerscale=3)
axes[0].grid(True, alpha=0.3)

for lbl, col in cmap.items():
    m = df_clean['label'] == lbl
    axes[1].scatter(df_clean[m]['taudust'], df_clean[m]['tsurf'],
                    c=col, label=lbl, alpha=0.5, s=6)

axes[1].set_xlabel('Dust Optical Depth (taudust)')
axes[1].set_ylabel('Surface Temperature K (tsurf)')
axes[1].set_title('Dust Storm Detection — Anomalies Highlighted')
axes[1].legend(markerscale=3)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('mars_anomaly_map.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 2 saved!")
print("\n=== DONE! Your Mars ML project is running! ===")
# ── Final Summary ──────────────────────────────────────────
print("\n=== ANOMALY CHARACTERISTICS ===")
print("\nNormal observations (mean values):")
print(df_clean[df_clean['label']=='Normal'][features].mean().round(3))

print("\nAnomalous observations (mean values):")
print(df_clean[df_clean['label']=='Anomaly'][features].mean().round(3))

print("\nKey finding:")
normal_dust  = df_clean[df_clean['label']=='Normal']['taudust'].mean()
anomaly_dust = df_clean[df_clean['label']=='Anomaly']['taudust'].mean()
print(f"Average dust in normal:  {normal_dust:.3f}")
print(f"Average dust in anomaly: {anomaly_dust:.3f}")
print(f"Anomalies have {anomaly_dust/normal_dust:.1f}x more dust — DUST STORMS DETECTED!")

# Save dataset
df_clean.to_csv('mars_anomaly_results.csv', index=False)
print("\nResults saved to mars_anomaly_results.csv")
print("\n=== PROJECT COMPLETE ===")