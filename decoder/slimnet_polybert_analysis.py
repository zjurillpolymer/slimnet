"""Interpretability analysis for polyBERT-SLIMNet on PI1070.

Usage:
    python decoder/slimnet_polybert_analysis.py

Generates figures/ directory with:
  1. pred_vs_actual.png  — parity plots per task
  2. embedding_tsne.png  — polyBERT embedding space
  3. scaling_params.png  — α, β, γ distributions per task
  4. error_by_class.png  — error by polymer class
  5. dp_sensitivity.png  — property vs DP through scaling law
  6. parameter_correlation.png  — α-β-γ correlations with chain features
"""
import os, sys, math
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colormaps
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from decoder.slimnet_polybert import (
    PI1070_PolyBERT, SlimNet_Head, collate_fn,
    precompute_polybert_embeddings,
    DATA_PATH, CACHE_PATH, CKPT_PATH, POLYBERT_DIM,
    TARGET_COLS, CHAIN_COLS, ORDER_COLS,
)

FIGS = os.path.join(ROOT, 'figures')
os.makedirs(FIGS, exist_ok=True)

TARGET_UNITS = {
    'thermal_diffusivity': r'mm$^2$/s',
    'static_dielectric_const': r'$\varepsilon$',
    'linear_expansion': r'1/K',
}
TARGET_LABELS = {
    'thermal_diffusivity': 'Thermal Diffusivity',
    'static_dielectric_const': 'Dielectric Constant',
    'linear_expansion': 'Linear Expansion',
}

DEVICE = torch.device('mps' if torch.backends.mps.is_available()
                       else 'cuda' if torch.cuda.is_available()
                       else 'cpu')
print(f"Device: {DEVICE}")

# ════════════════════════════════════════════════
# 1.  Load data & model
# ════════════════════════════════════════════════

df_raw = pd.read_csv(DATA_PATH)
embeddings = precompute_polybert_embeddings(df_raw, CACHE_PATH if os.path.exists(
    os.path.dirname(CACHE_PATH)) else None)
dataset = PI1070_PolyBERT(DATA_PATH, embeddings)

# Use the same split as training
np.random.seed(42)
n_total = len(dataset)
idx = np.random.permutation(n_total)
n_train = int(0.8 * n_total)
n_valid = int(0.1 * n_total)
train_idx, valid_idx, test_idx = (
    idx[:n_train], idx[n_train:n_train + n_valid], idx[n_train + n_valid:])

# Should use the full dataset for analysis
full_loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)

y_full = dataset.targets
chain_full = dataset.chain
order_full = dataset.order

# Normalization stats
y_mean = y_full[train_idx].mean(dim=0)
y_std = y_full[train_idx].std(dim=0) + 1e-8

# Load model
head = SlimNet_Head(input_dim=POLYBERT_DIM)
state = torch.load(CKPT_PATH, map_location='cpu')
head.load_state_dict(state)
head.to(DEVICE)
head.eval()
print(f"Loaded checkpoint: {CKPT_PATH}")

# ════════════════════════════════════════════════
# 2.  Run predictions (full dataset)
# ════════════════════════════════════════════════

all_preds, all_targets = [], []
all_alphas, all_betas, all_gammas = [], [], []
all_embeddings = []

with torch.no_grad():
    for emb, chain, order, y in full_loader:
        emb, chain, order = emb.to(DEVICE), chain.to(DEVICE), order.to(DEVICE)
        pred_norm = head(emb, chain, order)
        pred_phys = pred_norm * y_std.to(DEVICE) + y_mean.to(DEVICE)

        all_preds.append(pred_phys.cpu())
        all_targets.append(y.cpu())
        all_embeddings.append(emb.cpu())

        a, b, g = head.extract_params(emb, chain, order)
        all_alphas.append(a.cpu())
        all_betas.append(b.cpu())
        all_gammas.append(g.cpu())

preds = torch.cat(all_preds)
targets = torch.cat(all_targets)
alphas = torch.cat(all_alphas)
betas = torch.cat(all_betas)
gammas = torch.cat(all_gammas)
emb_all = torch.cat(all_embeddings)

n_full = len(dataset)
print(f"Predictions: {n_full} samples")

# ════════════════════════════════════════════════
# 3.  Parity plots (predicted vs actual)
# ════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for i, (name, ax) in enumerate(zip(TARGET_COLS, axes)):
    p, t = preds[:, i], targets[:, i]
    lo, hi = min(p.min(), t.min()), max(p.max(), t.max())
    margin = (hi - lo) * 0.05
    lo -= margin; hi += margin

    ax.scatter(t, p, s=6, alpha=0.4, c='#1f77b4', edgecolors='none')
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1, alpha=0.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f'Actual {TARGET_LABELS[name]}')
    ax.set_ylabel(f'Predicted {TARGET_LABELS[name]}')

    r2 = 1 - ((p - t)**2).sum() / ((t - t.mean())**2).sum()
    rmse = (p - t).pow(2).mean().sqrt()
    ax.set_title(f'{TARGET_LABELS[name]}\nRMSE={rmse:.4f}  R²={r2:.3f}')
    ax.set_aspect('equal')

plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'pred_vs_actual.png'), dpi=150)
print("  ✓ pred_vs_actual.png")

# ════════════════════════════════════════════════
# 4.  t-SNE of polyBERT embeddings
# ════════════════════════════════════════════════

print("Computing PCA of polyBERT embeddings...")
pca = PCA(n_components=2, random_state=42)
emb_2d = pca.fit_transform(emb_all.numpy())
print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for i, (name, ax) in enumerate(zip(TARGET_COLS, axes)):
    scatter = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=targets[:, i],
                         s=5, cmap='viridis', alpha=0.7, edgecolors='none')
    plt.colorbar(scatter, ax=ax, label=TARGET_LABELS[name])
    ax.set_title(f'polyBERT embedding → {TARGET_LABELS[name]}')
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
    ax.tick_params(labelleft=False, labelbottom=False)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'embedding_tsne.png'), dpi=150)
print("  ✓ embedding_tsne.png")

# ════════════════════════════════════════════════
# 5.  Scaling-law parameter distributions
# ════════════════════════════════════════════════

fig, axes = plt.subplots(3, 3, figsize=(12, 10))
param_names = ['α (prefactor)', 'β (exponent base)', 'γ (exponent)']
param_data = [alphas, betas, gammas]
colors = ['#e74c3c', '#3498db', '#2ecc71']

for row, (pdata, pname) in enumerate(zip(param_data, param_names)):
    for col, target_name in enumerate(TARGET_COLS):
        ax = axes[row, col]
        vals = pdata[:, col].numpy()
        ax.hist(vals, bins=30, color=colors[col], alpha=0.7, edgecolor='white')
        ax.axvline(vals.mean(), color='black', ls='--', lw=1,
                   label=f'μ={vals.mean():.3f}')
        ax.set_xlabel(pname)
        ax.set_ylabel('Count')
        ax.set_title(f'{TARGET_LABELS[target_name]}')
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'scaling_params.png'), dpi=150)
print("  ✓ scaling_params.png")

# ════════════════════════════════════════════════
# 6.  Error by polymer class
# ════════════════════════════════════════════════

# Map polymer_class from df_raw (before filter)
df = pd.read_csv(DATA_PATH)
valid_mask = []
for smi in df['smiles']:
    psmiles = smi.replace('*', '[*]')
    valid_mask.append('[*]' in psmiles)
df = df[valid_mask].reset_index(drop=True)

class_names = df['polymer_class'].astype(str)
unique_classes = sorted(class_names.unique())

error_per_sample = (preds - targets).abs()
df_err = pd.DataFrame({
    'class': class_names,
    **{f'err_{c}': error_per_sample[:, i].numpy()
       for i, c in enumerate(TARGET_COLS)},
    **{f'pred_{c}': preds[:, i].numpy()
       for i, c in enumerate(TARGET_COLS)},
    **{f'target_{c}': targets[:, i].numpy()
       for i, c in enumerate(TARGET_COLS)},
})

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for i, (name, ax) in enumerate(zip(TARGET_COLS, axes)):
    err_col = f'err_{name}'
    grouped = df_err.groupby('class')[err_col].mean()
    classes = grouped.index.astype(str)
    counts = df_err.groupby('class').size()

    bars = ax.bar(range(len(classes)), grouped.values, color=colors[i], alpha=0.7)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_xlabel('Polymer Class')
    ax.set_ylabel(f'Mean |Error| ({TARGET_UNITS[name]})')
    ax.set_title(f'{TARGET_LABELS[name]}')
    ax.tick_params(axis='x', labelsize=5)

    # Overlay sample count
    for j, (cls, cnt) in enumerate(counts.items()):
        ax.text(j, grouped[cls], str(cnt), ha='center', va='bottom', fontsize=5)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'error_by_class.png'), dpi=150)
print("  ✓ error_by_class.png")

# ════════════════════════════════════════════════
# 7.  Sensitivity: Property vs DP through scaling law
# ════════════════════════════════════════════════

# Create artificial DP sweep for the first polymer
sample_smi = df['smiles'].iloc[0]
sample_emb = embeddings[0:1].to(DEVICE)
sample_v = head.input_proj(sample_emb)  # 600 → 128
sample_order = order_full[0:1].to(DEVICE)

base_chain = chain_full[0:1].clone()  # [1, 3]
dp_values = torch.linspace(0.5, 3.0, 50)  # standardized DP range

preds_sweep = []
for dp in dp_values:
    c = base_chain.to(DEVICE).clone()
    c[0, 1] = dp  # change DP (2nd column of chain features)

    with torch.no_grad():
        v_poly = torch.cat([sample_v, c, sample_order.to(DEVICE)], dim=-1)
        a = head.alpha_nets[0](sample_v)
        b = head.beta_nets[0](v_poly)
        g = head.gamma_nets[0](v_poly)

    preds_sweep.append({
        'alpha': float(torch.sigmoid(a[0, 0])),
        'beta': float(F.softplus(b[0, 0]) + 1.0),
        'gamma': float(F.softplus(g[0, 0])),
    })

fig, ax = plt.subplots(figsize=(8, 4.5))
for key, label, style in [('alpha', 'α (prefactor)', '-'),
                            ('beta', 'β (exponent base)', '--'),
                            ('gamma', 'γ (exponent)', ':')]:
    vals = [p[key] for p in preds_sweep]
    ax.plot(dp_values.numpy(), vals, style, label=label, lw=2)

ax.set_xlabel('DP (standardized)')
ax.set_ylabel('Parameter value')
ax.set_title('Scaling-law parameter sensitivity to DP\n(first polymer)')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'dp_sensitivity.png'), dpi=150)
print("  ✓ dp_sensitivity.png")

# ════════════════════════════════════════════════
# 8.  Correlation: α, β, γ vs chain features
# ════════════════════════════════════════════════

chain_names = ['MW', 'DP', 'Density']
all_params = {
    'α': alphas[:, 0],  # thermal_diffusivity
    'β': betas[:, 0],
    'γ': gammas[:, 0],
}

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for row, (pname, pvals) in enumerate(all_params.items()):
    for col, (cname, cvals) in enumerate(zip(chain_names,
                                              [chain_full[:, 0], chain_full[:, 1], chain_full[:, 2]])):
        ax = axes[row, col]
        ax.scatter(cvals.numpy(), pvals.numpy(), s=4, alpha=0.3, c='#2c3e50')
        r = np.corrcoef(cvals.numpy(), pvals.numpy())[0, 1]
        ax.set_xlabel(cname); ax.set_ylabel(pname)
        ax.set_title(f'r = {r:.3f}', fontsize=10)
        ax.tick_params(labelsize=8)

plt.suptitle('α, β, γ correlation with chain features\n(thermal_diffusivity)', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'parameter_correlation.png'), dpi=150)
print("  ✓ parameter_correlation.png")

# ════════════════════════════════════════════════
# Summary
# ════════════════════════════════════════════════

print(f"\n{'='*50}")
print(f"Figures saved to {FIGS}/")
print(f"{'='*50}")

# Per-task summary
print(f"\nPer-task performance:")
for i, name in enumerate(TARGET_COLS):
    rmse = (preds[:, i] - targets[:, i]).pow(2).mean().sqrt()
    mae = (preds[:, i] - targets[:, i]).abs().mean()
    r2 = 1 - ((preds[:, i] - targets[:, i])**2).sum() / \
         ((targets[:, i] - targets[:, i].mean())**2).sum()
    print(f"  {name:30s}  RMSE={rmse:.6f}  MAE={mae:.6f}  R²={r2:.3f}")

print(f"\nScaling-law parameters (mean ± std):")
for i, name in enumerate(TARGET_COLS):
    print(f"  {name:30s}  "
          f"α={alphas[:, i].mean():.3f}±{alphas[:, i].std():.3f}  "
          f"β={betas[:, i].mean():.3f}±{betas[:, i].std():.3f}  "
          f"γ={gammas[:, i].mean():.3f}±{gammas[:, i].std():.3f}")
