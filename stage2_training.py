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
import os
import torch.nn.functional as F
from preprocessing import PEARL_FMRI, FMRI_INDICES, FMRI_TIMEPOINTS, prepare_stage2_tabular, load_pearl_windows, load_fmri_clip
import nibabel as nib
import matplotlib.pyplot as plt
from stage1_training import TSLANetEEG
TOTAL_EPOCHS = 30
WARMUP_EPOCHS = 10
FAIRLORA_EPOCHS = 20
EEG_FS = 250
EEG_WINDOW = 2500
EEG_MAX_WINDOWS = 24
FMRI_TIMEPOINTS = 12
WARM_BATCH = 2
LORA_BATCH = 32
WARM_LR = 0.0002
LORA_LR = 0.0005
WEIGHT_DECAY = 0.0001
FUSION_DIM = 128
LORA_RANK = 8
LORA_ALPHA = 16
FAIR_LAMBDA = 0.1
MODALITY_DROPOUT = 0.1

class ConvNeXt3DBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.depthwise = nn.Conv3d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.expand = nn.Conv3d(dim, dim * 4, kernel_size=1)
        self.reduce = nn.Conv3d(dim * 4, dim, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.reduce(x)
        return x + residual

class FMRI4DEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 16, kernel_size=4, stride=4), nn.GroupNorm(1, 16), nn.GELU())
        self.block1 = ConvNeXt3DBlock(16)
        self.down1 = nn.Sequential(nn.Conv3d(16, 32, kernel_size=2, stride=2), nn.GroupNorm(1, 32), nn.GELU())
        self.block2 = ConvNeXt3DBlock(32)
        self.down2 = nn.Sequential(nn.Conv3d(32, 64, kernel_size=2, stride=2), nn.GroupNorm(1, 64), nn.GELU())
        self.block3 = ConvNeXt3DBlock(64)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Linear(64, FUSION_DIM)
        self.temporal_pos = nn.Parameter(torch.zeros(1, FMRI_TIMEPOINTS, FUSION_DIM))
        temporal_layer = nn.TransformerEncoderLayer(d_model=FUSION_DIM, nhead=4, dim_feedforward=FUSION_DIM * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(temporal_layer, num_layers=1)
        self.norm = nn.LayerNorm(FUSION_DIM)

    def forward(self, x):
        b, t, c, d, h, w = x.shape
        x = x.reshape(b * t, c, d, h, w)
        x = self.stem(x)
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        x = self.down2(x)
        x = self.block3(x)
        x = self.pool(x).flatten(1)
        x = self.proj(x)
        x = x.reshape(b, t, FUSION_DIM)
        x = x + self.temporal_pos
        x = self.temporal(x)
        x = self.norm(x)
        return x.mean(dim=1)

class LoRALinear(nn.Module):

    def __init__(self, in_features, out_features, rank=LORA_RANK, alpha=LORA_ALPHA):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=np.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank
        self.enabled = False

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + self.scale * self.B(self.A(x))
        return out

class MissingAwareFusion(nn.Module):

    def __init__(self, static_dim, blood_dim):
        super().__init__()
        self.eeg_proj = LoRALinear(256, FUSION_DIM)
        self.fmri_proj = LoRALinear(FUSION_DIM, FUSION_DIM)
        self.static_proj = LoRALinear(static_dim, FUSION_DIM)
        self.blood_proj = LoRALinear(blood_dim, FUSION_DIM)
        self.missing_tokens = nn.Parameter(torch.randn(4, FUSION_DIM) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(4, FUSION_DIM) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, FUSION_DIM) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=FUSION_DIM, nhead=4, dim_feedforward=FUSION_DIM * 3, dropout=0.15, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(FUSION_DIM)
        self.classifier = LoRALinear(FUSION_DIM, 2)

    def set_lora(self, enabled):
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.enabled = enabled

    def freeze_for_fairlora(self):
        for p in self.parameters():
            p.requires_grad = False
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.A.weight.requires_grad = True
                module.B.weight.requires_grad = True
        self.missing_tokens.requires_grad = True
        self.modality_embed.requires_grad = True
        self.cls_token.requires_grad = True
        for p in self.norm.parameters():
            p.requires_grad = True

    def forward(self, eeg, fmri, static, blood, masks):
        if self.training and MODALITY_DROPOUT > 0:
            random_drop = torch.rand_like(masks) < MODALITY_DROPOUT
            random_drop[:, 2] = False
            masks = masks * (~random_drop).float()
        tokens = torch.stack([self.eeg_proj(eeg), self.fmri_proj(fmri), self.static_proj(static), self.blood_proj(blood)], dim=1)
        missing = self.missing_tokens.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        tokens = torch.where(masks.unsqueeze(-1) > 0.5, tokens, missing)
        tokens = tokens + self.modality_embed.unsqueeze(0)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        sequence = torch.cat([cls, tokens], dim=1)
        sequence = self.transformer(sequence)
        fused = self.norm(sequence[:, 0])
        return self.classifier(fused)

class Stage2Model(nn.Module):

    def __init__(self, static_dim, blood_dim):
        super().__init__()
        self.fmri_encoder = FMRI4DEncoder()
        self.fusion = MissingAwareFusion(static_dim, blood_dim)

    def forward(self, eeg, fmri, static, blood, masks):
        batch_size = eeg.shape[0]
        fmri_embedding = torch.zeros(batch_size, FUSION_DIM, device=eeg.device, dtype=torch.float32)
        available = torch.where(masks[:, 1] > 0.5)[0]
        if len(available) > 0:
            z = self.fmri_encoder(fmri[available])
            fmri_embedding = fmri_embedding.index_copy(0, available, z.float())
        return self.fusion(eeg, fmri_embedding, static, blood, masks)

def soft_equalized_odds(positive_probability, target, group):
    penalties = []
    for label_value in [0, 1]:
        means = []
        for group_value in [0, 1]:
            mask = (target == label_value) & (group == group_value)
            if mask.any():
                means.append(positive_probability[mask].mean())
        if len(means) == 2:
            penalties.append(torch.abs(means[0] - means[1]))
    if not penalties:
        return positive_probability.new_tensor(0.0)
    return torch.stack(penalties).mean()
STAGE1_DIR = ROOT / '06_models/Stage1_TSLANet_EEG_30Epochs/repository'
MODEL_DIR = ROOT / '06_models/Stage2_PEARL_FairLoRA_v2_30Epochs/repository'
GRADCAM_RESULT_DIR = ROOT / '07_results/Stage2_PEARL_FairLoRA_v2/repository/GradCAM_fMRI'
FIG_DIR = ROOT / '03_figures/gradcam_stage2_fmri/repository'

def load_frozen_encoder(device):
    encoder = TSLANetEEG()
    encoder.head = nn.Identity()
    state = torch.load(STAGE1_DIR / 'stage1_TSLANet_encoder_clean.pt', map_location='cpu', weights_only=False)
    encoder.load_state_dict(state['encoder_state'], strict=True)
    encoder.requires_grad_(False)
    return encoder.to(device).eval()

@torch.no_grad()
def extract_eeg_features(frame, masks, device):
    encoder = load_frozen_encoder(device)
    features = np.zeros((len(frame), 256), dtype=np.float32)
    for i, sid in enumerate(tqdm(frame['participant_id'], desc='Frozen EEG representation transfer')):
        if masks[i, 0] <= 0.5:
            continue
        windows = load_pearl_windows(str(sid))
        if windows is None:
            masks[i, 0] = 0
            continue
        x = torch.from_numpy(windows).to(device)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            z = encoder(x)
        features[i] = torch.cat((z.mean(dim=0), z.std(dim=0, unbiased=False)), dim=0).float().cpu().numpy()
    del encoder
    torch.cuda.empty_cache()
    return features

def prepare_fmri_inputs(frame, masks):
    clips = np.zeros((len(frame), FMRI_TIMEPOINTS, 1, 49, 73, 73), dtype=np.float16)
    for i, sid in enumerate(tqdm(frame['participant_id'], desc='Loading ordered fMRI clips')):
        if masks[i, 1] <= 0.5:
            continue
        path = PEARL_FMRI / str(sid) / f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz'
        if not path.exists():
            masks[i, 1] = 0
            continue
        _, clip = load_fmri_clip(str(sid))
        clips[i, :, 0] = clip.astype(np.float16)
        del clip
        gc.collect()
    return clips

def make_dataset(eeg, fmri, static, blood, masks, targets, sex, age):
    return TensorDataset(*(torch.from_numpy(x) for x in (eeg, fmri, static, blood, masks, targets, sex, age)))

def forward_batch(model, batch, device, compact):
    eeg, fmri, static, blood, masks, y, sex, age = batch
    eeg, static, blood, masks = (x.to(device, dtype=torch.float32) for x in (eeg, static, blood, masks))
    fmri = fmri.to(device, dtype=torch.float32) if compact else fmri.to(device)
    y, sex, age = (x.to(device) for x in (y, sex, age))
    logits = model.fusion(eeg, fmri, static, blood, masks) if compact else model(eeg, fmri, static, blood, masks)
    return (logits, y, sex, age)

def joint_objective(logits, target, sex, age, criterion):
    positive_probability = torch.softmax(logits, dim=1)[:, 1]
    demographic_penalty = (soft_equalized_odds(positive_probability, target, sex) + soft_equalized_odds(positive_probability, target, age)) / 2
    return criterion(logits, target) + FAIR_LAMBDA * demographic_penalty

@torch.no_grad()
def checkpoint_objective(model, loader, criterion, device):
    model.eval()
    logits, targets, sexes, ages = ([], [], [], [])
    for batch in loader:
        z, y, sex, age = forward_batch(model, batch, device, True)
        logits.append(z)
        targets.append(y)
        sexes.append(sex)
        ages.append(age)
    return joint_objective(torch.cat(logits), torch.cat(targets), torch.cat(sexes), torch.cat(ages), criterion).item()

def warmup(model, loader, criterion, device):
    model.fusion.set_lora(False)
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=WARM_LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda')
    latest = MODEL_DIR / 'repository_warmup_latest.pt'
    final = MODEL_DIR / 'repository_warmup_final.pt'
    start = 1
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state['model_state'], strict=True)
        optimizer.load_state_dict(state['optimizer_state'])
        scaler.load_state_dict(state['scaler_state'])
        start = state['epoch'] + 1
    for epoch in range(start, WARMUP_EPOCHS + 1):
        model.train()
        for batch in tqdm(loader, desc=f'Multimodal warm-up {epoch}/{WARMUP_EPOCHS}', leave=False):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits, y, _, _ = forward_batch(model, batch, device, False)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scaler_state': scaler.state_dict()}, latest)
    save_checkpoint(model.state_dict(), final)

@torch.no_grad()
def extract_fmri_embeddings(model, clips, masks, device):
    model.eval()
    model.fmri_encoder.requires_grad_(False)
    features = np.zeros((len(clips), FUSION_DIM), dtype=np.float32)
    indices = np.where(masks[:, 1] > 0.5)[0]
    for start in tqdm(range(0, len(indices), 2), desc='Frozen fMRI representation extraction'):
        batch = indices[start:start + 2]
        x = torch.from_numpy(clips[batch]).to(device)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            z = model.fmri_encoder(x)
        features[batch] = z.float().cpu().numpy()
    return features

def train_fairlora(model, train_loader, val_loader, criterion, device, age_threshold):
    model.fusion.set_lora(True)
    model.fusion.freeze_for_fairlora()
    model.fmri_encoder.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum((p.numel() for p in trainable)) != 10024 or sum((p.numel() for p in model.parameters())) != 619562:
        raise RuntimeError('Stage-2 architecture does not match manuscript.')
    optimizer = torch.optim.AdamW(trainable, lr=LORA_LR, weight_decay=WEIGHT_DECAY)
    latest = MODEL_DIR / 'repository_fairlora_latest.pt'
    best = MODEL_DIR / 'repository_fairlora_best.pt'
    start, best_objective = (1, float('inf'))
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state['model_state'], strict=True)
        optimizer.load_state_dict(state['optimizer_state'])
        start = state['epoch'] - WARMUP_EPOCHS + 1
        best_objective = state['checkpoint_objective']
    for epoch in range(start, FAIRLORA_EPOCHS + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f'FairLoRA adaptation {epoch}/{FAIRLORA_EPOCHS}', leave=False):
            logits, y, sex, age = forward_batch(model, batch, device, True)
            optimizer.zero_grad(set_to_none=True)
            loss = joint_objective(logits, y, sex, age, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        objective = checkpoint_objective(model, val_loader, criterion, device)
        improved = objective < best_objective
        best_objective = min(best_objective, objective)
        state = {'epoch': WARMUP_EPOCHS + epoch, 'phase': 'fairlora', 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'checkpoint_objective': best_objective, 'target': 'APOE_e4_carrier', 'age_threshold': age_threshold, 'fair_lambda': FAIR_LAMBDA, 'lora_rank': LORA_RANK, 'lora_alpha': LORA_ALPHA, 'fmri_timepoints': FMRI_TIMEPOINTS, 'fmri_indices': FMRI_INDICES.tolist()}
        if improved:
            save_checkpoint(state, best)
        save_checkpoint(state, latest)
    selected = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(selected['model_state'], strict=True)
    model.fusion.set_lora(True)
    model.eval()
    return model

def calculate_gradcam(model, sid, eeg, static, blood, mask, device):
    nii_img, clip = load_fmri_clip(sid)
    eeg_tensor = torch.from_numpy(eeg[None]).to(device, dtype=torch.float32)
    fmri_tensor = torch.from_numpy(clip[None, :, None]).to(device, dtype=torch.float32).requires_grad_(True)
    static_tensor = torch.from_numpy(static[None]).to(device, dtype=torch.float32)
    blood_tensor = torch.from_numpy(blood[None]).to(device, dtype=torch.float32)
    mask_tensor = torch.from_numpy(mask[None]).to(device, dtype=torch.float32)
    storage = {}

    def forward_hook(module, inputs, output):
        storage['activation'] = output
        output.retain_grad()
    handle = model.fmri_encoder.block2.register_forward_hook(forward_hook)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            logits = model(eeg_tensor, fmri_tensor, static_tensor, blood_tensor, mask_tensor)
            selected_class = int(logits.argmax(dim=1).item())
            logits[0, selected_class].backward()
        activation = storage['activation']
        gradient = activation.grad
        if activation.shape[0] != FMRI_TIMEPOINTS or gradient is None:
            raise RuntimeError('Unexpected Grad-CAM activation or gradient.')
        channel_weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((channel_weights * activation).sum(dim=1))
        temporal_score = cam.mean(dim=(1, 2, 3)).detach().cpu().numpy()
        if np.ptp(temporal_score) > 1e-12:
            temporal_normalized = (temporal_score - temporal_score.min()) / np.ptp(temporal_score)
        else:
            temporal_normalized = np.ones(FMRI_TIMEPOINTS, dtype=np.float32)
        cam_up = F.interpolate(cam.unsqueeze(1), size=(49, 73, 73), mode='trilinear', align_corners=False).squeeze(1).detach().cpu().numpy()
        weights = np.maximum(temporal_score, 0)
        if weights.sum() <= 1e-12:
            weights = np.ones(FMRI_TIMEPOINTS, dtype=np.float32)
        weights = weights / weights.sum()
        spatial_cam = np.sum(cam_up * weights[:, None, None, None], axis=0)
        spatial_cam -= spatial_cam.min()
        if spatial_cam.max() > 0:
            spatial_cam /= spatial_cam.max()
        background = np.sum(clip * weights[:, None, None, None], axis=0)
        hotspot = tuple((int(v) for v in np.unravel_index(np.argmax(spatial_cam), spatial_cam.shape)))
        cam_xyz = np.transpose(spatial_cam, (2, 1, 0)).astype(np.float32)
        cam_nii = nib.Nifti1Image(cam_xyz, nii_img.affine, nii_img.header)
        cam_nii.set_data_dtype(np.float32)
        nib.save(cam_nii, str(GRADCAM_RESULT_DIR / f'{sid}_fMRI_GradCAM.nii.gz'))
        pd.DataFrame({'sampled_volume': FMRI_INDICES, 'temporal_relevance': temporal_normalized, 'aggregation_weight': weights}).to_csv(GRADCAM_RESULT_DIR / f'{sid}_temporal_GradCAM.csv', index=False)
        return (background, spatial_cam, temporal_normalized, hotspot)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

def plot_gradcam(sid, background, cam, temporal, hotspot):
    z, y, x = hotspot
    positive = background[background > 0]
    vmax = np.percentile(positive, 99) if positive.size else 1.0
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), gridspec_kw={'width_ratios': [1, 1, 1, 1.4]})
    views = [(background[z], cam[z], 'Axial'), (background[:, y, :], cam[:, y, :], 'Coronal'), (background[:, :, x], cam[:, :, x], 'Sagittal')]
    for ax, (bg, hm, title) in zip(axes[:3], views):
        ax.imshow(np.rot90(bg), cmap='gray', vmin=0, vmax=vmax)
        rotated = np.rot90(hm)
        overlay = ax.imshow(rotated, cmap='jet', vmin=0, vmax=1, alpha=np.where(rotated > 0, 0.55 * rotated, 0))
        ax.set_title(title)
        ax.axis('off')
    axes[3].plot(FMRI_INDICES, temporal, marker='o', linewidth=1.8)
    axes[3].axvline(FMRI_INDICES[int(np.argmax(temporal))], linestyle='--', alpha=0.7)
    axes[3].set_xlabel('Sampled fMRI volume')
    axes[3].set_ylabel('Normalized temporal relevance')
    axes[3].set_ylim(0, 1.05)
    axes[3].set_title('Temporal Grad-CAM')
    fig.colorbar(overlay, ax=axes[:3], fraction=0.025, pad=0.02, label='Spatial relevance')
    fig.savefig(FIG_DIR / f'{sid}_4D_fMRI_GradCAM.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

def generate_gradcam(model, frame, val_idx, eeg, static, blood, masks, device):
    GRADCAM_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [i for i in val_idx if masks[i, 1] > 0.5]
    candidates.sort(key=lambda i: (not bool(np.all(masks[i] > 0.5)), str(frame.iloc[i]['participant_id'])))
    requested = [s.strip() for s in os.environ.get('FAIRLORA_GRADCAM_SUBJECTS', '').split(',') if s.strip()]
    if requested:
        eligible = {str(frame.iloc[i]['participant_id']): i for i in candidates}
        if any((s not in eligible for s in requested)):
            raise ValueError('Grad-CAM subjects must be validation participants with available fMRI.')
        candidates = [eligible[s] for s in requested]
    else:
        candidates = candidates[:3]
    model.requires_grad_(False)
    for i in tqdm(candidates, desc='Spatial-temporal Grad-CAM', unit='subject'):
        sid = str(frame.iloc[i]['participant_id'])
        result = calculate_gradcam(model, sid, eeg[i], static[i], blood[i], masks[i], device)
        plot_gradcam(sid, *result)
        gc.collect()
        torch.cuda.empty_cache()

def main():
    mount_drive()
    device = configure_runtime()
    frame, train_idx, val_idx, static, blood, masks, sex, age, age_threshold = prepare_stage2_tabular()
    targets = frame['target'].to_numpy(dtype=np.int64)
    eeg = extract_eeg_features(frame, masks, device)
    clips = prepare_fmri_inputs(frame, masks)
    model = Stage2Model(static.shape[1], blood.shape[1]).to(device)
    counts = np.bincount(targets[train_idx], minlength=2)
    weights = torch.tensor(len(train_idx) / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)
    warmup_final = MODEL_DIR / 'repository_warmup_final.pt'
    if warmup_final.exists():
        model.load_state_dict(torch.load(warmup_final, map_location=device, weights_only=True), strict=True)
    else:
        dataset = make_dataset(eeg, clips, static, blood, masks, targets, sex, age)
        warm_loader = DataLoader(Subset(dataset, train_idx.tolist()), batch_size=WARM_BATCH, shuffle=True, num_workers=0)
        warmup(model, warm_loader, criterion, device)
        del dataset, warm_loader
    fmri = extract_fmri_embeddings(model, clips, masks, device)
    del clips
    gc.collect()
    torch.cuda.empty_cache()
    compact = make_dataset(eeg, fmri, static, blood, masks, targets, sex, age)
    train_loader = DataLoader(Subset(compact, train_idx.tolist()), batch_size=LORA_BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(compact, val_idx.tolist()), batch_size=LORA_BATCH, shuffle=False, num_workers=0)
    model = train_fairlora(model, train_loader, val_loader, criterion, device, age_threshold)
    generate_gradcam(model, frame, val_idx, eeg, static, blood, masks, device)
if __name__ == '__main__':
    main()
