import gc
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Subset
from tqdm.auto import tqdm
from dataset_download import ROOT, mount_drive

def configure_runtime():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime in Google Colab.')
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True
    return torch.device('cuda')

def save_checkpoint(state, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.writing.pt')
    torch.save(state, temporary)
    temporary.replace(destination)
from preprocessing import CHANNELS, LABEL_MAP, TARGET_FS, WINDOW_SEC, WINDOW_SIZE, EEG_CACHE, SPLIT_DIR
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
EMBED_DIM = 128
DEPTH = 2
PATCH_SIZE = 50
PATCH_STRIDE = 25
DROPOUT = 0.15

class PatchEmbed(nn.Module):

    def __init__(self, in_channels, embed_dim, patch_size, stride):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, embed_dim, kernel_size=patch_size, stride=stride)

    def forward(self, x):
        x = self.proj(x)
        return x.transpose(1, 2)

class AdaptiveSpectralBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, 2) * 0.02)
        self.weight_high = nn.Parameter(torch.randn(dim, 2) * 0.02)
        self.threshold = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        dtype = x.dtype
        xf = torch.fft.rfft(x.float(), dim=1, norm='ortho')
        weight = torch.view_as_complex(self.weight)
        out = xf * weight
        energy = torch.abs(xf).pow(2).sum(dim=-1)
        median = energy.median(dim=1, keepdim=True).values
        norm_energy = energy / (median + 1e-06)
        threshold = torch.sigmoid(self.threshold)
        mask = (norm_energy > threshold).float()
        mask = mask.unsqueeze(-1)
        high_weight = torch.view_as_complex(self.weight_high)
        out = out + xf * mask * high_weight
        x = torch.fft.irfft(out, n=x.shape[1], dim=1, norm='ortho')
        return x.to(dtype)

class InteractiveConvBlock(nn.Module):

    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, hidden_dim, kernel_size=1)
        self.conv2 = nn.Conv1d(dim, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(hidden_dim, dim, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x.transpose(1, 2)
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x1a = self.drop(self.act(x1))
        x2a = self.drop(self.act(x2))
        out = x1 * x2a + x2 * x1a
        out = self.conv3(out)
        return out.transpose(1, 2)

class TSLABlock(nn.Module):

    def __init__(self, dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.asb = AdaptiveSpectralBlock(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.icb = InteractiveConvBlock(dim, dim * 3, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.asb(self.norm1(x)))
        x = x + self.drop(self.icb(self.norm2(x)))
        return x

class TSLANetEEG(nn.Module):

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels=19, embed_dim=EMBED_DIM, patch_size=PATCH_SIZE, stride=PATCH_STRIDE)
        n_patches = (WINDOW_SIZE - PATCH_SIZE) // PATCH_STRIDE + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, EMBED_DIM))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([TSLABlock(EMBED_DIM, DROPOUT) for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, 3)

    def encode(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x.mean(dim=1)

    def forward(self, x):
        features = self.encode(x)
        return self.head(features)
MODEL_DIR = ROOT / '06_models/Stage1_TSLANet_EEG_30Epochs/repository'

def build_ram_dataset(frame):
    all_X, all_y = ([], [])
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc='Loading prepared EEG', unit='subject'):
        sid = str(row['participant_id'])
        with np.load(EEG_CACHE / f'{sid}.npz', allow_pickle=False) as data:
            all_X.append(data['X'])
            all_y.append(data['y'])
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    del all_X, all_y
    gc.collect()
    return TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

def checkpoint_objective(model, loader, criterion, device):
    model.eval()
    total, count = (0.0, 0)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                loss = criterion(model(x), y)
            total += loss.item() * len(y)
            count += len(y)
    return total / count

def main():
    mount_drive()
    device = configure_runtime()
    frame = pd.read_csv(SPLIT_DIR / '01_ds004504_all_with_split.csv')
    train_subjects = frame[frame['split'] == 'train'].copy()
    val_subjects = frame[frame['split'] == 'val'].copy()
    if not set(train_subjects['participant_id']).isdisjoint(val_subjects['participant_id']):
        raise RuntimeError('Participant overlap detected.')
    train_dataset = build_ram_dataset(train_subjects)
    val_dataset = build_ram_dataset(val_subjects)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    model = TSLANetEEG().to(device)
    if sum((p.numel() for p in model.parameters())) != 630405:
        raise RuntimeError('Stage-1 architecture does not match manuscript.')
    counts = train_subjects['diagnosis'].map(LABEL_MAP).value_counts().sort_index().values
    weights = torch.tensor(len(train_subjects) / (3 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-06)
    scaler = torch.amp.GradScaler('cuda')
    latest = MODEL_DIR / 'repository_latest_checkpoint.pt'
    best = MODEL_DIR / 'repository_best_checkpoint.pt'
    start_epoch, best_objective = (1, float('inf'))
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state['model_state'], strict=True)
        optimizer.load_state_dict(state['optimizer_state'])
        scheduler.load_state_dict(state['scheduler_state'])
        scaler.load_state_dict(state['scaler_state'])
        start_epoch = state['epoch'] + 1
        best_objective = state['checkpoint_objective']
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        for x, y in tqdm(train_loader, desc=f'Stage 1 epoch {epoch}/{EPOCHS}', leave=False):
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        objective = checkpoint_objective(model, val_loader, criterion, device)
        scheduler.step()
        improved = objective < best_objective
        best_objective = min(best_objective, objective)
        state = {'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict(), 'checkpoint_objective': best_objective}
        if improved:
            save_checkpoint(state, best)
        save_checkpoint(state, latest)
    selected = torch.load(best, map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model_state'], strict=True)
    encoder = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith('head.')}
    save_checkpoint({'encoder_state': encoder, 'channels': CHANNELS, 'target_fs': TARGET_FS, 'window_seconds': WINDOW_SEC, 'embed_dim': EMBED_DIM, 'depth': DEPTH, 'patch_size': PATCH_SIZE, 'patch_stride': PATCH_STRIDE, 'best_epoch': selected['epoch']}, MODEL_DIR / 'stage1_TSLANet_encoder_clean.pt')
if __name__ == '__main__':
    main()
