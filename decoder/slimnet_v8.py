import os
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

# ================= 设置与优化 =================
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision('highest')
torch.manual_seed(42)
np.random.seed(42)

# ================= 路径配置 =================
_script_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_script_dir, 'base_model_molecule_encoder')):
    ROOT = _script_dir
elif os.path.isdir(os.path.join(os.path.dirname(_script_dir), 'base_model_molecule_encoder')):
    ROOT = os.path.dirname(_script_dir)
else:
    ROOT = _script_dir

os.environ['SLIMNET_ROOT'] = ROOT
sys.path.append(os.path.join(ROOT, 'base_model_molecule_encoder'))

from data_loader import PI1070
from Schnet_model_monomer import Schnet_monomer

# ================= 准备数据 =================
_csv_path = os.path.join(ROOT, 'data/PI1070.csv')
if not os.path.exists(_csv_path):
    _csv_path = os.path.join(ROOT, 'PI1070.csv')

dataset = PI1070(_csv_path)
n = len(dataset)
idx = np.random.permutation(n)
n_train = int(0.8 * n)
n_valid = int(0.1 * n)
train_idx = idx[:n_train]
valid_idx = idx[n_train:n_train + n_valid]
test_idx = idx[n_train + n_valid:]

train_dataset = dataset[train_idx]
valid_dataset = dataset[valid_idx]
test_dataset = dataset[test_idx]

trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
validloader = DataLoader(valid_dataset, batch_size=32, shuffle=False)
testloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

y_train = torch.cat([batch.y for batch in trainloader])
y_mean = y_train.mean(dim=0)
y_std = y_train.std(dim=0) + 1e-6
print(f'y_mean: {y_mean}')
print(f'y_std:  {y_std}')


# ================= 模型定义（完全解耦的标度律 SLIMNet） =================
class SlimNet(nn.Module):
    def __init__(self, v_dim=128, out_channels=3):
        super().__init__()
        self.out_channels = out_channels

                # α: 只由单体特征 V_monomer 决定（前因子由局域化学环境决定）
        self.linear_alpha = nn.ModuleList([nn.Linear(v_dim, 1) for _ in range(out_channels)])
        # β, γ: 由 V_monomer + 链参数 + 有序度共同决定（全局拓扑特征）
        polymer_dim = v_dim + 3 + 1  # V_monomer + chain + order
        self.linear_beta  = nn.ModuleList([nn.Linear(polymer_dim, 1) for _ in range(out_channels)])
        self.linear_gamma = nn.ModuleList([nn.Linear(polymer_dim, 1) for _ in range(out_channels)])

        # 论文中有序部分的修正通道（纯数据驱动分支）
        self.mlp_ordered = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels)
        )

        # 物理层安全初始化（β, γ 初始偏向小值，防止早期 β^γ 爆炸）
        for i in range(out_channels):
            nn.init.normal_(self.linear_beta[i].weight, std=0.02)
            nn.init.constant_(self.linear_beta[i].bias, -0.5)
            nn.init.normal_(self.linear_gamma[i].weight, std=0.02)
            nn.init.constant_(self.linear_gamma[i].bias, -0.5)

    def forward(self, x, v_monomer):
        # 聚合聚合物特征（链参数 + 有序度），输入给 β, γ
        v_polymer = torch.cat([v_monomer, x.chain, x.order], dim=-1)
        v_polymer = F.dropout(v_polymer, p=0.1, training=self.training)

        # 分别计算每个通道的标度律无序项贡献
        disordered_chunks = []
        for i in range(self.out_channels):
            # α: 只由单体特征决定（前因子）
            alpha_i = torch.sigmoid(self.linear_alpha[i](v_monomer))

            # β, γ: 由聚合物全局特征决定
            beta_i = F.softplus(self.linear_beta[i](v_polymer)) + 1.0  # β ≥ 1
            gamma_i = F.softplus(self.linear_gamma[i](v_polymer)).clamp(max=3.0)

            # β ≥ 1 保证了 log(β) ≥ 0，对数空间计算稳定
            phi_disordered_i = alpha_i * torch.exp(gamma_i * torch.log(beta_i))
            disordered_chunks.append(phi_disordered_i)

        attr_disordered = torch.cat(disordered_chunks, dim=-1)  # 形状: [Batch, 3]

        # 论文中的现实有序偏离修正
        attr_ordered = self.mlp_ordered(x.order)  # 形状: [Batch, 3]

        # 总输出 = 标度律理想无序预测 + 有序项非标度修正
        attr_final = attr_disordered + attr_ordered
        return attr_final


# ================= 训练初始化 =================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

encoder = Schnet_monomer(hidden_dim=128, n_layers=6)
_enc_path = os.path.join(ROOT, 'base_model_molecule_encoder/best_schnet.pt')
if not os.path.exists(_enc_path):
    _enc_path = os.path.join(ROOT, 'best_schnet.pt')
encoder.load_state_dict(torch.load(_enc_path, map_location=device))

# 保持冻结状态，专注于外层多任务学习
for param in encoder.parameters():
    param.requires_grad = False

model = SlimNet(v_dim=128, out_channels=3).to(device)
encoder.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)


# ================= 训练与验证逻辑 =================
def train_epoch(loader):
    model.train()
    encoder.eval()
    total_loss = 0
    for batch in loader:
        batch = batch.to(device)

        with torch.no_grad():
            _, v_monomer = encoder(batch.z, batch.pos, batch.edge_index, batch.batch, return_v=True)

        optimizer.zero_grad()
        output = model(batch, v_monomer)
        y = batch.y

        target_norm = (y - y_mean.to(device)) / y_std.to(device)

        # 计算 3 个物理通道独立的 MSE 损失
        loss_dim0 = F.mse_loss(output[:, 0], target_norm[:, 0])
        loss_dim1 = F.mse_loss(output[:, 1], target_norm[:, 1])
        loss_dim2 = F.mse_loss(output[:, 2], target_norm[:, 2])

        # 🛠️ 既然通道已经物理隔离不再打架，恢复平权损失评估
        loss = (loss_dim0 + loss_dim1 + loss_dim2) / 3.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def valid_epoch(loader):
    model.eval()
    encoder.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    for batch in loader:
        batch = batch.to(device)
        _, v_monomer = encoder(batch.z, batch.pos, batch.edge_index, batch.batch, return_v=True)

        out = model(batch, v_monomer)
        y = batch.y

        target_norm = (y - y_mean.to(device)) / y_std.to(device)
        loss = (F.mse_loss(out[:, 0], target_norm[:, 0]) + \
                F.mse_loss(out[:, 1], target_norm[:, 1]) + \
                F.mse_loss(out[:, 2], target_norm[:, 2])) / 3.0

        total_loss += loss.item() * batch.num_graphs

        preds = out * y_std.to(device) + y_mean.to(device)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    return total_loss / len(loader.dataset), torch.cat(all_preds), torch.cat(all_targets)


def main():
    epochs = 300
    train_hist, val_hist = [], []
    best_val_loss = float('inf')

    os.makedirs(os.path.join(ROOT, 'decoder'), exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(trainloader)
        val_loss, preds, targets = valid_epoch(validloader)

        train_hist.append(train_loss)
        val_hist.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(ROOT, 'decoder/best_slimnet.pt'))

        if epoch % 10 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}/{epochs}  '
                  f'train_loss={train_loss:.4f}  val_loss={val_loss:.4f}')

    # 测试最终效果
    model.load_state_dict(torch.load(os.path.join(ROOT, 'decoder/best_slimnet.pt')))
    test_loss, preds, targets = valid_epoch(testloader)
    print(f'\nTest  loss={test_loss:.4f}')

    try:
        from plot_results import plot_all
        plot_all(train_hist, val_hist, preds.numpy(), targets.numpy())
    except ImportError:
        print("Could not import plot_results.")


if __name__ == '__main__':
    main()