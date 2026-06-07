"""SLIMNet with polyBERT encoder (replaces SchNet).

polyBERT encodes polymer SMILES → 600-dim embedding → projected to 128-dim
SlimNet scaling-law head predicts 3 properties from monomer embedding + chain/order.

Key advantages over SchNet:
  - No 3D conformer generation (avoids RDKit failures)
  - No TF32 NaN issues (no 3D convolution)
  - Pre-trained on 100M polymers
"""
import os, sys, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
import pandas as pd

# ── Config ───────────────────────────────────────────────
POLYBERT_MODEL = 'xushijie/polyBERT'
POLYBERT_DIM = 600
HIDDEN_DIM = 128
OUT_CHANNELS = 3          # thermal_diffusivity, dielectric_const, linear_expansion
CHAIN_DIM = 3             # mol_weight_monomer, DP, density
ORDER_DIM = 1             # nematic_order_parameter
BATCH_SIZE = 32
EPOCHS = 300
LR_HEAD = 1e-3
LR_ENCODER = 0            # 0 = frozen, >0 for fine-tune
WEIGHT_DECAY = 1e-4
DROPOUT = 0.1
GRAD_CLIP = 2.0

TARGET_COLS = ['thermal_diffusivity', 'static_dielectric_const', 'linear_expansion']
CHAIN_COLS = ['mol_weight_monomer', 'DP', 'density']
ORDER_COLS = ['nematic_order_parameter']

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data/PI1070.csv')
CACHE_PATH = os.path.join(ROOT, 'decoder', 'cache_polybert_embeddings.pt')
CKPT_PATH = os.path.join(ROOT, 'decoder', 'best_slimnet_polybert.pt')


# ═══════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════

def smiles_to_psmiles(smi: str) -> str:
    """Convert PI1070 SMILES (*CC*) to polyBERT PSMILES ([*]CC[*])."""
    return smi.replace('*', '[*]')


def precompute_polybert_embeddings(df, cache_path):
    """Precompute polyBERT embeddings for unique SMILES; returns per-row tensor."""
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached polyBERT embeddings: {cache_path}")
        return torch.load(cache_path, weights_only=True)

    model = SentenceTransformer(POLYBERT_MODEL)
    model.eval()

    unique_smiles = df['smiles'].unique().tolist()
    psmiles = [smiles_to_psmiles(s) for s in unique_smiles]

    print(f"Computing polyBERT embeddings for {len(psmiles)} unique polymers ...")
    embs = model.encode(psmiles, show_progress_bar=True, convert_to_tensor=True)

    smi_to_emb = dict(zip(unique_smiles, embs.cpu()))
    embeddings = torch.stack([smi_to_emb[s] for s in df['smiles']])

    if cache_path:
        torch.save(embeddings, cache_path)
        print(f"Cached: {cache_path}")

    del model
    return embeddings


class PI1070_PolyBERT(Dataset):
    """PI1070 dataset with precomputed polyBERT embeddings (no 3D conformer)."""

    def __init__(self, csv_path: str, embeddings: torch.Tensor | None = None):
        self.df = pd.read_csv(csv_path)
        self._filter_valid_smiles()
        print(f"PI1070 PolyBERT: {len(self.df)} valid polymers")

        # Targets, chain, order
        self.targets = torch.tensor(
            self.df[TARGET_COLS].values.astype(np.float32))
        self.chain = torch.tensor(
            self.df[CHAIN_COLS].values.astype(np.float32))
        self.order = torch.tensor(
            self.df[ORDER_COLS].values.astype(np.float32))

        for t in [self.targets, self.chain, self.order]:
            t[torch.isnan(t)] = 0.0

        # Standardize chain & order
        self.chain = (self.chain - self.chain.mean(dim=0)) / (self.chain.std(dim=0) + 1e-8)
        self.order = (self.order - self.order.mean(dim=0)) / (self.order.std(dim=0) + 1e-8)

        # Embeddings
        n = len(self.df)
        self.embeddings = embeddings if embeddings is not None else torch.zeros(n, POLYBERT_DIM)

    def _filter_valid_smiles(self):
        valid_mask = []
        for smi in self.df['smiles']:
            psmiles = smiles_to_psmiles(smi)
            valid_mask.append('[*]' in psmiles)
        self.df = self.df[valid_mask].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return (self.embeddings[idx], self.chain[idx], self.order[idx], self.targets[idx])


def collate_fn(batch):
    embs = torch.stack([b[0] for b in batch])
    chain = torch.stack([b[1] for b in batch])
    order = torch.stack([b[2] for b in batch])
    y = torch.stack([b[3] for b in batch])
    return embs, chain, order, y


# ═══════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════

class PolyBERT_Projection(nn.Module):
    """Frozen polyBERT → learned projection to SlimNet hidden dim."""

    def __init__(self, output_dim=HIDDEN_DIM, freeze=True):
        super().__init__()
        if freeze:
            self.encoder = SentenceTransformer(POLYBERT_MODEL)
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        else:
            self.encoder = SentenceTransformer(POLYBERT_MODEL)

        self.proj = nn.Linear(POLYBERT_DIM, output_dim)

    def forward(self, smiles_list):
        psmiles = [smiles_to_psmiles(s) for s in smiles_list]
        embs = self.encoder.encode(psmiles, convert_to_tensor=True,
                                   show_progress_bar=False)
        embs = embs.to(next(self.proj.parameters()).device)
        return self.proj(embs)

    def encode_batch(self, smiles_list, device='cpu'):
        """For precomputation: returns CPU tensor."""
        psmiles = [smiles_to_psmiles(s) for s in smiles_list]
        embs = self.encoder.encode(psmiles, convert_to_tensor=True,
                                   show_progress_bar=False)
        return embs.cpu()


class SlimNet_Head(nn.Module):
    """Scaling-law prediction head (same as original SlimNet).

    φ = α · β^γ + ordered_correction
    α = σ(linear(v_monomer))     — monomer-only
    β = softplus(linear(v_polymer)) + 1  — polymer-wide, β ≥ 1
    γ = softplus(linear(v_polymer))      — polymer-wide
    """

    def __init__(self, v_dim=HIDDEN_DIM, out_channels=OUT_CHANNELS,
                 input_dim=None):
        """input_dim: if set, projects to v_dim first (e.g. 600 polyBERT → 128)."""
        super().__init__()
        self.out_channels = out_channels
        if input_dim and input_dim != v_dim:
            self.input_proj = nn.Linear(input_dim, v_dim)
        else:
            self.input_proj = nn.Identity()
        polymer_dim = v_dim + CHAIN_DIM + ORDER_DIM

        # Per-channel scaling-law parameters
        self.alpha_nets = nn.ModuleList(
            [nn.Linear(v_dim, 1) for _ in range(out_channels)])
        self.beta_nets = nn.ModuleList(
            [nn.Linear(polymer_dim, 1) for _ in range(out_channels)])
        self.gamma_nets = nn.ModuleList(
            [nn.Linear(polymer_dim, 1) for _ in range(out_channels)])

        # Ordered (non-scaling) correction
        self.ordered_mlp = nn.Sequential(
            nn.Linear(ORDER_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels),
        )

    def forward(self, v_monomer, chain, order):
        v_monomer = self.input_proj(v_monomer)
        v_polymer = torch.cat([v_monomer, chain, order], dim=-1)
        v_polymer = F.dropout(v_polymer, p=DROPOUT, training=self.training)

        disordered = []
        for i in range(self.out_channels):
            alpha = torch.sigmoid(self.alpha_nets[i](v_monomer))
            beta = F.softplus(self.beta_nets[i](v_polymer)) + 1.0
            gamma = F.softplus(self.gamma_nets[i](v_polymer))
            disordered.append(alpha * torch.exp(gamma * torch.log(beta)))

        attr_disordered = torch.cat(disordered, dim=-1)
        attr_ordered = self.ordered_mlp(order)
        return attr_disordered + attr_ordered

    @torch.no_grad()
    def extract_params(self, v_monomer, chain, order):
        """Extract α, β, γ for interpretability."""
        v_monomer = self.input_proj(v_monomer)
        v_polymer = torch.cat([v_monomer, chain, order], dim=-1)
        alphas, betas, gammas = [], [], []
        for i in range(self.out_channels):
            alphas.append(torch.sigmoid(self.alpha_nets[i](v_monomer)))
            betas.append(F.softplus(self.beta_nets[i](v_polymer)) + 1.0)
            gammas.append(F.softplus(self.gamma_nets[i](v_polymer)))
        return torch.cat(alphas, -1), torch.cat(betas, -1), torch.cat(gammas, -1)


class SlimNet_PolyBERT(nn.Module):
    """Full model: polyBERT encoder + scaling-law head."""

    def __init__(self, freeze_encoder=True):
        super().__init__()
        self.encoder = PolyBERT_Projection(freeze=freeze_encoder)
        self.head = SlimNet_Head()

    def forward(self, embs, chain, order):
        return self.head(embs, chain, order)


# ═══════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def train():
    device = get_device()
    print(f"Device: {device}")

    # ── Precompute polyBERT embeddings ──
    df_raw = pd.read_csv(DATA_PATH)
    embeddings = precompute_polybert_embeddings(
        df_raw, CACHE_PATH if os.path.exists(os.path.dirname(CACHE_PATH)) else None)

    dataset = PI1070_PolyBERT(DATA_PATH, embeddings)
    n_total = len(dataset)
    print(f"Total samples: {n_total}")

    # ── Split ──
    idx = np.random.permutation(n_total)
    n_train = int(0.8 * n_total)
    n_valid = int(0.1 * n_total)
    train_idx, valid_idx, test_idx = (
        idx[:n_train], idx[n_train:n_train + n_valid], idx[n_train + n_valid:])

    train_ds = torch.utils.data.Subset(dataset, train_idx.tolist())
    valid_ds = torch.utils.data.Subset(dataset, valid_idx.tolist())
    test_ds  = torch.utils.data.Subset(dataset, test_idx.tolist())

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, BATCH_SIZE, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, collate_fn=collate_fn)

    # ── Normalisation ──
    y_train = dataset.targets[train_idx]
    y_mean = y_train.mean(dim=0)
    y_std  = y_train.std(dim=0) + 1e-8
    print(f"y_mean: {y_mean.tolist()}")
    print(f"y_std:  {y_std.tolist()}")

    # ── Model ──
    head = SlimNet_Head(input_dim=POLYBERT_DIM).to(device)

    total = sum(p.numel() for p in head.parameters())
    print(f"Trainable params (head): {total:,}")

    optimizer = torch.optim.Adam(head.parameters(), lr=LR_HEAD,
                                 weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val = float('inf')
    best_epoch = 0

    # ── Training loop ──
    for epoch in range(1, EPOCHS + 1):
        head.train()
        train_loss = 0

        for emb, chain, order, y in train_loader:
            emb, chain, order, y = (
                emb.to(device), chain.to(device), order.to(device), y.to(device))

            pred = head(emb, chain, order)
            target_norm = (y - y_mean.to(device)) / y_std.to(device)
            loss = F.mse_loss(pred, target_norm)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            optimizer.step()
            train_loss += loss.item() * len(emb)

        # ── Validation ──
        head.eval()
        val_loss = 0
        with torch.no_grad():
            for emb, chain, order, y in valid_loader:
                emb, chain, order, y = (
                    emb.to(device), chain.to(device), order.to(device), y.to(device))
                pred = head(emb, chain, order)
                target_norm = (y - y_mean.to(device)) / y_std.to(device)
                val_loss += F.mse_loss(pred, target_norm).item() * len(emb)

        avg_train = train_loss / n_train
        avg_val   = val_loss / n_valid
        scheduler.step()

        if avg_val < best_val:
            best_val = avg_val
            best_epoch = epoch
            torch.save(head.state_dict(), CKPT_PATH)

        if epoch % 10 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={avg_train:.6f}  val={avg_val:.6f}  lr={lr:.2e}")

    # ── Test ──
    head.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    head.eval()
    test_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for emb, chain, order, y in test_loader:
            emb, chain, order, y = (
                emb.to(device), chain.to(device), order.to(device), y.to(device))
            pred = head(emb, chain, order)
            target_norm = (y - y_mean.to(device)) / y_std.to(device)
            test_loss += F.mse_loss(pred, target_norm).item() * len(emb)

            preds_phys = pred * y_std.to(device) + y_mean.to(device)
            all_preds.append(preds_phys.cpu())
            all_targets.append(y.cpu())

    test_loss /= len(test_ds)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    # Per-task test RMSE (original scale)
    rmse_per_task = (all_preds - all_targets).pow(2).mean(dim=0).sqrt()
    task_names = TARGET_COLS
    print(f"\n{'='*50}")
    print(f"Test  loss (norm): {test_loss:.6f}")
    print(f"Best val loss:     {best_val:.6f} @ epoch {best_epoch}")
    print(f"\nPer-task test RMSE:")
    for name, rmse in zip(task_names, rmse_per_task):
        print(f"  {name:30s}  {rmse:.6f}")
    print(f"  {'mean':30s}  {rmse_per_task.mean():.6f}")

    # ── Extract scaling-law parameters ──
    print(f"\n{'='*50}")
    print("Scaling-law parameters (mean ± std):")
    head.eval()
    all_a, all_b, all_g = [], [], []
    for emb, chain, order, y in test_loader:
        emb, chain, order = emb.to(device), chain.to(device), order.to(device)
        a, b, g = head.extract_params(emb, chain, order)
        all_a.append(a.cpu())
        all_b.append(b.cpu())
        all_g.append(g.cpu())
    alpha = torch.cat(all_a)
    beta = torch.cat(all_b)
    gamma = torch.cat(all_g)
    for i, name in enumerate(task_names):
        print(f"  {name:30s}  "
              f"α={alpha[:, i].mean():.3f}±{alpha[:, i].std():.3f}  "
              f"β={beta[:, i].mean():.3f}±{beta[:, i].std():.3f}  "
              f"γ={gamma[:, i].mean():.3f}±{gamma[:, i].std():.3f}")
    print(f"\nCheckpoint: {CKPT_PATH}")


if __name__ == '__main__':
    train()
