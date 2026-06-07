"""SLIMNet with LoRA-fine-tuned polyBERT encoder.

polyBERT (DeBERTaV2, 12 layers, 25M params) → LoRA (rank 8, 345K params)
→ projection to 128-dim → SlimNet scaling-law head.

Strategy:
  - Freeze all original polyBERT weights
  - Inject LoRA adapters into attention (query_proj, key_proj, value_proj)
  - Train LoRA adapters + projection + SlimNet head (~424K total)
  - Small batch size (8) with gradient accumulation
"""
import os, sys, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from peft import LoraConfig, get_peft_model
import pandas as pd

# ── Config ───────────────────────────────────────────────
POLYBERT_MODEL = 'xushijie/polyBERT'
POLYBERT_DIM = 600
HIDDEN_DIM = 128
OUT_CHANNELS = 3
CHAIN_DIM = 3
ORDER_DIM = 1
BATCH_SIZE = 8
GRAD_ACCUM = 4              # effective batch = 32
EPOCHS = 300
LR_LORA = 1e-4
LR_HEAD = 1e-3
LR_PROJ = 1e-3
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
GRAD_CLIP = 1.0
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1

TARGET_COLS = ['thermal_diffusivity', 'static_dielectric_const', 'linear_expansion']
CHAIN_COLS = ['mol_weight_monomer', 'DP', 'density']
ORDER_COLS = ['nematic_order_parameter']

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data/PI1070.csv')
CKPT_PATH = os.path.join(ROOT, 'decoder', 'best_slimnet_polybert_lora.pt')


# ═══════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════

def smiles_to_psmiles(smi: str) -> str:
    return smi.replace('*', '[*]')


class PI1070_PolyBERT_Text(Dataset):
    """PI1070 dataset returning SMILES text + chain/order/target.
    No precomputed embeddings — polyBERT runs each batch.
    """

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self._filter_valid_smiles()
        print(f"PI1070 PolyBERT-LoRA: {len(self.df)} valid polymers")

        self.targets = torch.tensor(
            self.df[TARGET_COLS].values.astype(np.float32))
        self.chain = torch.tensor(
            self.df[CHAIN_COLS].values.astype(np.float32))
        self.order = torch.tensor(
            self.df[ORDER_COLS].values.astype(np.float32))

        for t in [self.targets, self.chain, self.order]:
            t[torch.isnan(t)] = 0.0

        self.chain = (self.chain - self.chain.mean(dim=0)) / (self.chain.std(dim=0) + 1e-8)
        self.order = (self.order - self.order.mean(dim=0)) / (self.order.std(dim=0) + 1e-8)

    def _filter_valid_smiles(self):
        valid_mask = []
        for smi in self.df['smiles']:
            valid_mask.append('[*]' in smiles_to_psmiles(smi))
        self.df = self.df[valid_mask].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return (self.df.iloc[idx]['smiles'],
                self.chain[idx], self.order[idx], self.targets[idx])


def collate_text(batch):
    smiles_list = [b[0] for b in batch]
    chain = torch.stack([b[1] for b in batch])
    order = torch.stack([b[2] for b in batch])
    y = torch.stack([b[3] for b in batch])
    return smiles_list, chain, order, y


# ═══════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════

class PolyBERT_LoRA(nn.Module):
    """polyBERT with LoRA adapters on attention layers."""

    def __init__(self, lora_r=LORA_R, hidden_dim=HIDDEN_DIM):
        super().__init__()
        st = SentenceTransformer(POLYBERT_MODEL)

        # Freeze everything first
        for p in st.parameters():
            p.requires_grad = False

        # Apply LoRA to the underlying HF model
        lora_config = LoraConfig(
            r=lora_r, lora_alpha=lora_r * 2,
            target_modules=['query_proj', 'key_proj', 'value_proj'],
            lora_dropout=LORA_DROPOUT, bias='none',
        )
        st[0].auto_model = get_peft_model(st[0].auto_model, lora_config)

        self.st = st
        self.tokenizer = st[0].tokenizer
        self.proj = nn.Linear(POLYBERT_DIM, hidden_dim)

    def forward(self, texts):
        tokens = self.tokenizer(
            [smiles_to_psmiles(t) for t in texts],
            padding=True, truncation=True, max_length=128,
            return_tensors='pt',
        )
        tokens = {k: v.to(self.st.device) for k, v in tokens.items()}

        output = self.st[0].auto_model(**tokens)
        emb = output.last_hidden_state

        # Mean pooling
        mask = tokens['attention_mask'].unsqueeze(-1).float()
        emb = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        return self.proj(emb)


class SlimNet_Head(nn.Module):
    """Same scaling-law head as the frozen version."""

    def __init__(self, v_dim=HIDDEN_DIM, out_channels=OUT_CHANNELS):
        super().__init__()
        self.out_channels = out_channels
        polymer_dim = v_dim + CHAIN_DIM + ORDER_DIM

        self.alpha_nets = nn.ModuleList(
            [nn.Linear(v_dim, 1) for _ in range(out_channels)])
        self.beta_nets = nn.ModuleList(
            [nn.Linear(polymer_dim, 1) for _ in range(out_channels)])
        self.gamma_nets = nn.ModuleList(
            [nn.Linear(polymer_dim, 1) for _ in range(out_channels)])

        self.ordered_mlp = nn.Sequential(
            nn.Linear(ORDER_DIM, 64), nn.ReLU(),
            nn.Linear(64, out_channels),
        )

    def forward(self, v_monomer, chain, order):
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
        v_polymer = torch.cat([v_monomer, chain, order], dim=-1)
        alphas, betas, gammas = [], [], []
        for i in range(self.out_channels):
            alphas.append(torch.sigmoid(self.alpha_nets[i](v_monomer)))
            betas.append(F.softplus(self.beta_nets[i](v_polymer)) + 1.0)
            gammas.append(F.softplus(self.gamma_nets[i](v_polymer)))
        return torch.cat(alphas, -1), torch.cat(betas, -1), torch.cat(gammas, -1)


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

    # ── Data ──
    dataset = PI1070_PolyBERT_Text(DATA_PATH)
    n_total = len(dataset)

    idx = np.random.permutation(n_total)
    n_train = int(0.8 * n_total)
    n_valid = int(0.1 * n_total)
    train_idx, valid_idx, test_idx = (
        idx[:n_train], idx[n_train:n_train + n_valid], idx[n_train + n_valid:])

    train_ds = torch.utils.data.Subset(dataset, train_idx.tolist())
    valid_ds = torch.utils.data.Subset(dataset, valid_idx.tolist())
    test_ds  = torch.utils.data.Subset(dataset, test_idx.tolist())

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, collate_fn=collate_text)
    valid_loader = DataLoader(valid_ds, BATCH_SIZE, collate_fn=collate_text)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, collate_fn=collate_text)

    # ── Normalisation ──
    y_train = dataset.targets[train_idx]
    y_mean = y_train.mean(dim=0)
    y_std  = y_train.std(dim=0) + 1e-8
    print(f"y_mean: {y_mean.tolist()}")
    print(f"y_std:  {y_std.tolist()}")

    # ── Model ──
    print("Loading polyBERT + LoRA (this may take a moment)...")
    lora_encoder = PolyBERT_LoRA().to(device)
    head = SlimNet_Head().to(device)

    # Separate LoRA params from proj params (avoid overlap)
    proj_params = list(lora_encoder.proj.parameters())
    lora_params = [p for p in lora_encoder.st[0].auto_model.parameters() if p.requires_grad]
    head_params = list(head.parameters())

    total_trainable = sum(p.numel() for p in lora_params + proj_params + head_params)
    print(f"Trainable params: {total_trainable:,}")
    print(f"  LoRA: {sum(p.numel() for p in lora_params):,}")
    print(f"  Proj: {sum(p.numel() for p in proj_params):,}")
    print(f"  Head: {sum(p.numel() for p in head_params):,}")

    optimizer = torch.optim.AdamW([
        {'params': lora_params, 'lr': LR_LORA},
        {'params': proj_params, 'lr': LR_PROJ},
        {'params': head_params, 'lr': LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val = float('inf')
    best_epoch = 0

    # ── Training ──
    for epoch in range(1, EPOCHS + 1):
        lora_encoder.train()
        head.train()
        train_loss = 0
        optimizer.zero_grad()

        for i, (smiles_list, chain, order, y) in enumerate(train_loader):
            chain, order, y = chain.to(device), order.to(device), y.to(device)

            v = lora_encoder(smiles_list)
            pred = head(v, chain, order)

            target_norm = (y - y_mean.to(device)) / y_std.to(device)
            loss = F.mse_loss(pred, target_norm)
            loss = loss / GRAD_ACCUM
            loss.backward()

            train_loss += loss.item() * len(smiles_list) * GRAD_ACCUM

            if (i + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(lora_encoder.parameters()) + list(head.parameters()), GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad()

        # Flush remaining gradients
        if (len(train_loader)) % GRAD_ACCUM != 0:
            torch.nn.utils.clip_grad_norm_(
                list(lora_encoder.parameters()) + list(head.parameters()), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()

        # ── Validation ──
        lora_encoder.eval()
        head.eval()
        val_loss = 0
        with torch.no_grad():
            for smiles_list, chain, order, y in valid_loader:
                chain, order, y = chain.to(device), order.to(device), y.to(device)
                v = lora_encoder(smiles_list)
                pred = head(v, chain, order)
                target_norm = (y - y_mean.to(device)) / y_std.to(device)
                val_loss += F.mse_loss(pred, target_norm).item() * len(smiles_list)

        avg_train = train_loss / n_train
        avg_val   = val_loss / n_valid
        scheduler.step()

        if avg_val < best_val:
            best_val = avg_val
            best_epoch = epoch
            torch.save({
                'encoder': lora_encoder.state_dict(),
                'head': head.state_dict(),
            }, CKPT_PATH)

        if epoch % 10 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={avg_train:.6f}  val={avg_val:.6f}  lr={lr:.2e}")

    # ── Test ──
    ckpt = torch.load(CKPT_PATH, map_location=device)
    lora_encoder.load_state_dict(ckpt['encoder'])
    head.load_state_dict(ckpt['head'])
    lora_encoder.eval()
    head.eval()

    test_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for smiles_list, chain, order, y in test_loader:
            chain, order, y = chain.to(device), order.to(device), y.to(device)
            v = lora_encoder(smiles_list)
            pred = head(v, chain, order)
            target_norm = (y - y_mean.to(device)) / y_std.to(device)
            test_loss += F.mse_loss(pred, target_norm).item() * len(smiles_list)

            preds_phys = pred * y_std.to(device) + y_mean.to(device)
            all_preds.append(preds_phys.cpu())
            all_targets.append(y.cpu())

    test_loss /= len(test_ds)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    rmse_per_task = (all_preds - all_targets).pow(2).mean(dim=0).sqrt()

    print(f"\n{'='*50}")
    print(f"Test  loss (norm): {test_loss:.6f}")
    print(f"Best val loss:     {best_val:.6f} @ epoch {best_epoch}")
    print(f"\nPer-task test RMSE:")
    for name, rmse in zip(TARGET_COLS, rmse_per_task):
        print(f"  {name:30s}  {rmse:.6f}")
    print(f"  {'mean':30s}  {rmse_per_task.mean():.6f}")

    # ── Scaling-law params ──
    print(f"\n{'='*50}")
    print("Scaling-law parameters (mean ± std):")
    all_a, all_b, all_g = [], [], []
    for smiles_list, chain, order, y in test_loader:
        chain, order = chain.to(device), order.to(device)
        v = lora_encoder(smiles_list)
        a, b, g = head.extract_params(v, chain, order)
        all_a.append(a.cpu())
        all_b.append(b.cpu())
        all_g.append(g.cpu())
    alpha = torch.cat(all_a)
    beta = torch.cat(all_b)
    gamma = torch.cat(all_g)
    for i, name in enumerate(TARGET_COLS):
        print(f"  {name:30s}  "
              f"α={alpha[:, i].mean():.3f}±{alpha[:, i].std():.3f}  "
              f"β={beta[:, i].mean():.3f}±{beta[:, i].std():.3f}  "
              f"γ={gamma[:, i].mean():.3f}±{gamma[:, i].std():.3f}")
    print(f"\nCheckpoint: {CKPT_PATH}")


if __name__ == '__main__':
    train()
