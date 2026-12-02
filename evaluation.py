import argparse
import gc
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, balanced_accuracy_score, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.preprocessing import label_binarize
from tqdm.auto import tqdm
from dataset_download import ROOT, EEG_ADFTD, PEARL, mount_drive
from preprocessing import SPLIT_DIR, EEG_CACHE, PEARL_FMRI, LABEL_MAP, prepare_stage2_tabular, load_fmri_clip, find_pearl_eeg
from stage1_training import TSLANetEEG, MODEL_DIR as STAGE1_DIR
from stage2_training import Stage2Model, MODEL_DIR as STAGE2_DIR, extract_eeg_features, generate_gradcam
import mne
import nibabel as nib

DIAGNOSTIC_CLASSES = ['AD', 'FTD', 'HC']
CARRIER_CLASSES = ['Non-carrier', 'Carrier']
FAIRNESS_NAMES = ['DP', 'EOpp', 'EOdds']
BASELINES = {
    'multimodal_mlp': 'Multimodal MLP',
    'multimodal_lstm': 'Multimodal LSTM',
    'gated_multimodal_network': 'Gated Multimodal Network',
    'multimodal_attention_network': 'Multimodal Attention Network',
    'multimodal_transformer': 'Conventional Multimodal Transformer',
    'cross_attention_transformer': 'Cross-Attention Transformer'
}


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / '07_results/repository_evaluation')
    parser.add_argument('--stage1-checkpoint', type=Path, default=STAGE1_DIR / 'repository_best_checkpoint.pt')
    parser.add_argument('--stage2-checkpoint', type=Path, default=STAGE2_DIR / 'repository_fairlora_best.pt')
    parser.add_argument('--without-fairlora-checkpoint', type=Path)
    parser.add_argument('--baseline-predictions', type=Path)
    parser.add_argument('--stage1-history', type=Path)
    parser.add_argument('--stage2-history', type=Path)
    parser.add_argument('--dpi', type=int, default=1000)
    parser.add_argument('--skip-samples', action='store_true')
    parser.add_argument('--skip-gradcam', action='store_true')
    return parser.parse_args()


class FigureStore:
    def __init__(self, directory, dpi):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})

    def save(self, fig, name):
        fig.savefig(self.directory / f'{name}.png', dpi=self.dpi, bbox_inches='tight', pad_inches=0.12)
        fig.savefig(self.directory / f'{name}.pdf', bbox_inches='tight', pad_inches=0.12)
        plt.close(fig)

    def bars(self, values, title, name, ylabel='Participants', percentage=False):
        data = pd.Series(values, dtype=float)
        fig, ax = plt.subplots(figsize=(max(6.5, len(data) * 1.2), 4.5))
        bars = ax.bar(range(len(data)), data.values, color='#3977ab', width=0.68)
        ax.set_xticks(range(len(data)), data.index, rotation=18 if any(len(str(x)) > 15 for x in data.index) else 0, ha='center')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if percentage:
            ax.set_ylim(0, 110)
        else:
            ax.set_ylim(0, max(1, np.nanmax(data.values) * 1.18))
        for bar, value in zip(bars, data):
            if np.isfinite(value):
                ax.annotate(f'{value:.2f}%' if percentage else f'{value:g}', (bar.get_x()+bar.get_width()/2, value), xytext=(0,4), textcoords='offset points', ha='center', fontsize=9)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        self.save(fig, name)

    def grouped(self, data, title, name, ylabel='Participants', decimals=0):
        fig, ax = plt.subplots(figsize=(max(7, len(data.index) * 1.45), 4.8))
        x = np.arange(len(data.index))
        width = 0.8 / len(data.columns)
        for k, column in enumerate(data.columns):
            y = data[column].to_numpy(dtype=float)
            bars = ax.bar(x + (k - (len(data.columns)-1)/2)*width, y, width, label=str(column))
            for bar, value in zip(bars, y):
                if np.isfinite(value):
                    ax.annotate(f'{value:.{decimals}f}', (bar.get_x()+bar.get_width()/2, value), xytext=(0,4), textcoords='offset points', ha='center', fontsize=8)
        finite = data.to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        ax.set_ylim(0, max(0.01 if decimals else 1, finite.max()*1.24 if finite.size else 1))
        ax.set_xticks(x, data.index, rotation=20 if any(len(str(v)) > 14 for v in data.index) else 0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        self.save(fig, name)

    def matrix(self, matrix, labels, title, name):
        fig, ax = plt.subplots(figsize=(6,5.2))
        im = ax.imshow(matrix, cmap='Blues', vmin=0)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(matrix[i,j]), ha='center', va='center', fontsize=15, color='white' if matrix[i,j] > matrix.max()/2 else '#132c44')
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel('Predicted class')
        ax.set_ylabel('True class')
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        self.save(fig, name)


def load_checkpoint(path, model, device):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    weights = state.get('model_state', state)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    return state


def validate_split(frame):
    if not frame['participant_id'].is_unique:
        raise ValueError('Participant identifiers must be unique.')
    train = set(frame.loc[frame.split == 'train', 'participant_id'])
    val = set(frame.loc[frame.split == 'val', 'participant_id'])
    if not train or not val or train & val or len(train | val) != len(frame):
        raise ValueError('Invalid participant partition.')


@torch.inference_mode()
def stage1_predictions(frame, checkpoint, device):
    model = TSLANetEEG()
    state = load_checkpoint(checkpoint, model, device)
    rows = []
    for row in tqdm(frame.loc[frame.split == 'val'].sort_values('participant_id').itertuples(), desc='Stage 1 participant inference'):
        sid = str(row.participant_id)
        label = LABEL_MAP[row.diagnosis]
        with np.load(EEG_CACHE / f'{sid}.npz', allow_pickle=False) as cache:
            windows = cache['X']
            labels = cache['y']
        if len(windows) == 0 or not np.all(labels == label):
            raise ValueError(f'Invalid EEG cache for {sid}')
        probabilities = []
        for start in range(0, len(windows), 128):
            x = torch.as_tensor(windows[start:start+128], device=device, dtype=torch.float32)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                logits = model(x)
            probabilities.append(logits.float().softmax(1).cpu().numpy())
        p = np.concatenate(probabilities).mean(axis=0)
        rows.append({'participant_id': sid, 'true_label': label, 'predicted_label': int(np.argmax(p)), 'n_windows': len(windows), 'prob_AD': p[0], 'prob_FTD': p[1], 'prob_HC': p[2]})
    return pd.DataFrame(rows), state.get('epoch')


def multiclass_metrics(predictions):
    y = predictions.true_label.to_numpy(dtype=int)
    p = predictions[['prob_AD','prob_FTD','prob_HC']].to_numpy(dtype=float)
    pred = p.argmax(1)
    onehot = label_binarize(y, classes=[0,1,2])
    return {'Accuracy': accuracy_score(y,pred), 'Macro precision': precision_score(y,pred,average='macro',labels=[0,1,2],zero_division=0), 'Macro recall': recall_score(y,pred,average='macro',labels=[0,1,2],zero_division=0), 'Macro F1-score': f1_score(y,pred,average='macro',labels=[0,1,2],zero_division=0), 'Macro AUROC': roc_auc_score(onehot,p,average='macro'), 'Macro AUPRC': average_precision_score(onehot,p,average='macro'), 'Balanced accuracy': balanced_accuracy_score(y,pred)}


def binary_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid binary prediction arrays.')
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    sensitivity = tp/(tp+fn) if tp+fn else np.nan
    specificity = tn/(tn+fp) if tn+fp else np.nan
    both = np.unique(y).size == 2
    return {'Accuracy': accuracy_score(y,pred), 'Precision': precision_score(y,pred,zero_division=0), 'Recall': sensitivity, 'F1-score': f1_score(y,pred,zero_division=0), 'Specificity': specificity, 'Balanced accuracy': (sensitivity+specificity)/2, 'AUROC': roc_auc_score(y,p) if both else np.nan, 'AUPRC': average_precision_score(y,p) if both else np.nan, 'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp), 'Participants': len(y)}


def score_based_fairness(y, probability, group):
    y = np.asarray(y)
    probability = np.asarray(probability,dtype=float)
    group = np.asarray(group)
    if not (y.shape == probability.shape == group.shape):
        raise ValueError('Fairness inputs must have equal shape.')
    def difference(mask):
        a = probability[mask & (group == 0)]
        b = probability[mask & (group == 1)]
        return float(abs(a.mean()-b.mean())) if a.size and b.size else np.nan
    dp = difference(np.ones(len(y),dtype=bool))
    eopp = difference(y == 1)
    negative_gap = difference(y == 0)
    eodds = max(eopp,negative_gap) if np.isfinite(eopp) and np.isfinite(negative_gap) else np.nan
    return {'DP': dp, 'EOpp': eopp, 'EOdds': eodds}


def fairness_table(predictions):
    y = predictions.true_label.to_numpy()
    p = predictions.carrier_probability.to_numpy()
    return pd.DataFrame({attribute: score_based_fairness(y,p,predictions[column].to_numpy()) for attribute,column in [('Sex','sex_group'),('Age','age_group')]})


def subgroup_support(predictions):
    records = []
    for attr in ['sex_group','age_group']:
        for group, subset in predictions.groupby(attr,dropna=False):
            records.append({'attribute':attr,'group':group,'participants':len(subset),'non_carriers':int((subset.true_label==0).sum()),'carriers':int((subset.true_label==1).sum()),'mean_carrier_probability':subset.carrier_probability.mean()})
    return pd.DataFrame(records)


@torch.no_grad()
def fmri_features(model, frame, masks, device):
    features = np.zeros((len(frame),128),dtype=np.float32)
    for i in tqdm(np.flatnonzero(masks[:,1]>0.5),desc='fMRI participant inference'):
        sid = str(frame.iloc[i].participant_id)
        _, clip = load_fmri_clip(sid)
        x = torch.from_numpy(clip[None,:,None].astype(np.float16)).to(device)
        if device.type != 'cuda':
            x = x.float()
        with torch.amp.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            z = model.fmri_encoder(x)
        features[i] = z.float().cpu().numpy()[0]
        del clip,x,z
        gc.collect()
    return features


@torch.inference_mode()
def stage2_predictions(model, frame, eeg, static, blood, masks, sex, age, device):
    fmri = fmri_features(model,frame,masks,device)
    arrays = [eeg,fmri,static,blood,masks]
    probs = []
    for start in range(0,len(frame),32):
        batch = [torch.as_tensor(x[start:start+32],device=device,dtype=torch.float32) for x in arrays]
        logits = model.fusion(*batch)
        probs.append(logits.float().softmax(1)[:,1].cpu().numpy())
    p = np.concatenate(probs)
    out = pd.DataFrame({'participant_id':frame.participant_id.astype(str).to_numpy(),'true_label':frame.target.to_numpy(dtype=int),'carrier_probability':p,'predicted_label':(p>=0.5).astype(int),'sex_group':sex,'age_group':age,'EEG':masks[:,0].astype(int),'fMRI':masks[:,1].astype(int),'Blood':masks[:,3].astype(int)})
    out.loc[pd.to_numeric(frame.age,errors='coerce').isna().to_numpy(),'age_group'] = -1
    return out


def metrics_csv(metrics, destination):
    pd.DataFrame([metrics]).to_csv(destination,index=False)


def plot_curves(y, p, labels, store, prefix):
    if p.ndim == 1:
        y = y[:,None]
        p = p[:,None]
    for mode in ['ROC','PR']:
        fig, ax = plt.subplots(figsize=(6.5,5))
        for i, label in enumerate(labels):
            if np.unique(y[:,i]).size != 2:
                continue
            if mode == 'ROC':
                x, v, _ = roc_curve(y[:,i],p[:,i])
                score = roc_auc_score(y[:,i],p[:,i])
            else:
                v,x,_ = precision_recall_curve(y[:,i],p[:,i])
                score = average_precision_score(y[:,i],p[:,i])
            ax.plot(x,v,linewidth=1.8,label=f'{label} ({score:.3f})')
        if mode == 'ROC':
            ax.plot([0,1],[0,1],linestyle='--',color='gray',linewidth=1)
        ax.set(xlim=(0,1),ylim=(0,1.03),xlabel='False positive rate' if mode=='ROC' else 'Recall',ylabel='True positive rate' if mode=='ROC' else 'Precision',title=f'{prefix} participant-level {mode} curve')
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        store.save(fig,f'{prefix}_{mode}')


def plot_stage1(pred, store, out):
    metrics = multiclass_metrics(pred)
    pred.to_csv(out/'stage1_participant_predictions.csv',index=False)
    metrics_csv(metrics,out/'table_VII_stage1_metrics.csv')
    store.bars({k:v*100 for k,v in metrics.items() if k!='Balanced accuracy'},'Stage 1: EEG classification performance','fig19_stage1_performance','Performance (%)',True)
    cm = confusion_matrix(pred.true_label,pred.predicted_label,labels=[0,1,2])
    pd.DataFrame(cm,index=DIAGNOSTIC_CLASSES,columns=DIAGNOSTIC_CLASSES).to_csv(out/'stage1_confusion_matrix.csv')
    store.matrix(cm,DIAGNOSTIC_CLASSES,'Stage 1: Disease-wise confusion matrix','fig20_stage1_confusion_matrix')
    plot_curves(label_binarize(pred.true_label,classes=[0,1,2]),pred[['prob_AD','prob_FTD','prob_HC']].to_numpy(),DIAGNOSTIC_CLASSES,store,'stage1')


def plot_stage2(pred, model, store, out):
    metrics = binary_metrics(pred.true_label,pred.carrier_probability)
    pred.to_csv(out/'stage2_participant_predictions.csv',index=False)
    metrics_csv(metrics,out/'table_IX_stage2_metrics.csv')
    names = ['Accuracy','Precision','Recall','F1-score','Specificity','Balanced accuracy']
    store.bars({k:100*metrics[k] for k in names},'Stage 2: APOE ε4 carrier classification','fig26_stage2_performance','Performance (%)',True)
    cm = confusion_matrix(pred.true_label,pred.predicted_label,labels=[0,1])
    pd.DataFrame(cm,index=CARRIER_CLASSES,columns=CARRIER_CLASSES).to_csv(out/'stage2_confusion_matrix.csv')
    store.matrix(cm,CARRIER_CLASSES,'Stage 2: APOE ε4 confusion matrix','fig25_stage2_confusion_matrix')
    fairness = fairness_table(pred)
    fairness.to_csv(out/'table_VIII_score_based_fairness.csv')
    subgroup_support(pred).to_csv(out/'stage2_fairness_group_support.csv',index=False)
    store.grouped(fairness.rename(index={'DP':'Demographic parity','EOpp':'Equal opportunity','EOdds':'Equalized odds-related'}),'Stage 2: Demographic fairness','fig24_score_based_fairness','Absolute fairness gap',3)
    plot_curves(pred.true_label.to_numpy(),pred.carrier_probability.to_numpy(),['APOE ε4 carrier'],store,'stage2')
    model.fusion.freeze_for_fairlora()
    model.fmri_encoder.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    counts = {'Frozen':total-trainable,'Trainable':trainable}
    pd.DataFrame({'parameters':counts,'fraction':{k:v/total for k,v in counts.items()}}).to_csv(out/'stage2_parameter_counts.csv')
    fig,ax = plt.subplots(figsize=(6,4.8))
    ax.pie(list(counts.values()),labels=list(counts),autopct='%1.2f%%',startangle=90,colors=['#3977ab','#e6a144'],wedgeprops={'width':0.38,'edgecolor':'white'})
    ax.set_title('FairLoRA parameter distribution')
    store.save(fig,'fig23_parameter_distribution')


def plot_history(path, epoch, store, prefix, phase_boundary=None):
    if path is None:
        print(f'{prefix}: loss curves skipped; provide the genuine training-history CSV.')
        return
    history = pd.read_csv(path).sort_values('epoch')
    if not {'epoch','train_loss','val_loss'}.issubset(history.columns):
        raise ValueError(f'History must contain epoch, train_loss, val_loss: {path}')
    if history.epoch.duplicated().any() or not np.isfinite(history[['epoch','train_loss','val_loss']].to_numpy()).all():
        raise ValueError(f'Invalid history: {path}')
    fig,ax = plt.subplots(figsize=(8,4.8))
    ax.plot(history.epoch,history.train_loss,label='Training loss',linewidth=1.8)
    ax.plot(history.epoch,history.val_loss,label='Validation loss',linewidth=1.8)
    if epoch is not None:
        if epoch not in history.epoch.values:
            raise ValueError('Selected checkpoint epoch not present in history.')
        ax.axvline(epoch,color='gray',linestyle='--',label='Selected checkpoint')
    if phase_boundary is not None:
        ax.axvline(phase_boundary+0.5,color='black',linestyle=':',label='FairLoRA begins')
    ax.set(xlabel='Epoch',ylabel='Loss',title=f'{prefix}: Training and validation loss')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    store.save(fig,f'{prefix}_loss_trajectory')


def categorical_counts(frame, column, order=None):
    counts = frame[column].astype('string').fillna('Missing').value_counts()
    return counts.reindex(order,fill_value=0) if order is not None else counts


def split_counts(frame,column,order=None):
    data = pd.crosstab(frame[column].astype('string').fillna('Missing'),frame['split'])
    data = data.reindex(columns=['train','val'],fill_value=0).rename(columns={'train':'Training','val':'Validation'})
    return data.reindex(order,fill_value=0) if order is not None else data


def modality_patterns(masks):
    labels = []
    for mask in masks:
        present = [label for idx,label in [(0,'EEG'),(1,'fMRI'),(3,'Blood')] if mask[idx]>0.5]
        labels.append(' + '.join(present) if present else 'Structured metadata only')
    return labels


def plot_dataset_distributions(stage1, stage2, masks, store, out):
    s1 = stage1.copy()
    s2 = stage2.copy()
    s1['class'] = s1.diagnosis.map(LABEL_MAP).map(dict(enumerate(DIAGNOSTIC_CLASSES)))
    s2['carrier'] = s2.target.map(dict(enumerate(CARRIER_CLASSES)))
    s2['allele_dose'] = s2.APOE_haplotype.astype('string').str.lower().str.count('e4').astype(int)
    s2['pattern'] = modality_patterns(masks)
    for col,title,name in [('APOE_haplotype','APOE haplotype distribution','fig04_apoe_haplotype'),('allele_dose','APOE ε4 allele dose','fig05_apoe_allele_dose'),('PICALM_rs3851179','PICALM rs3851179 genotype','fig06_picalm')]:
        counts = categorical_counts(s2,col)
        counts.to_csv(out/f'{name}_counts.csv',header=['Participants'])
        store.bars(counts,title,name)
    history = pd.crosstab(s2.dementia_history_parents.astype('string').fillna('Missing'),s2.carrier).reindex(columns=CARRIER_CLASSES,fill_value=0)
    history.to_csv(out/'fig07_parental_history_by_carrier.csv')
    store.grouped(history,'Parental dementia history by carrier status','fig07_parental_history')
    fig,axes = plt.subplots(2,2,figsize=(11,8))
    for ax,col,title in zip(axes.flat,['APOE_haplotype','allele_dose','PICALM_rs3851179','dementia_history_parents'],['APOE haplotype','APOE ε4 dose','PICALM genotype','Parental dementia history']):
        counts = categorical_counts(s2,col)
        bars = ax.bar(range(len(counts)),counts.values,color='#3977ab')
        ax.set_xticks(range(len(counts)),counts.index.astype(str),rotation=20)
        ax.set_title(title)
        ax.set_ylabel('Participants')
        ax.bar_label(bars,padding=3,fontsize=8)
        ax.set_ylim(0,max(1,counts.max()*1.18))
    fig.tight_layout()
    store.save(fig,'fig08_genetic_family_history_summary')
    specs = [(s1,'class',DIAGNOSTIC_CLASSES,'Stage 1 diagnostic split','fig11_diagnosis_split'),(s2,'carrier',CARRIER_CLASSES,'Stage 2 carrier-status split','fig12_carrier_split'),(s2,'sex',None,'Stage 2 sex distribution','fig13_sex_split'),(s2,'pattern',None,'Missing-modality combinations','fig16_modality_patterns'),(s2,'PICALM_rs3851179',None,'PICALM genotype by partition','fig17_picalm_split'),(s2,'dementia_history_parents',None,'Parental dementia history by partition','fig18_parental_history_split')]
    for frame,col,order,title,name in specs:
        data = split_counts(frame,col,order)
        data.to_csv(out/f'{name}_counts.csv')
        store.grouped(data,title,name)
    fig,ax = plt.subplots(figsize=(8,4.8))
    age = pd.to_numeric(s2.age,errors='coerce')
    bins = np.histogram_bin_edges(age.dropna(),bins=12)
    for name,split,color in [('Training','train','#3977ab'),('Validation','val','#e39a36')]:
        ax.hist(age[s2.split==split].dropna(),bins=bins,alpha=0.65,label=name,color=color,edgecolor='white')
    ax.set(xlabel='Age (years)',ylabel='Participants',title='Stage 2 age distribution')
    ax.legend(frameon=False)
    store.save(fig,'fig14_age_distribution')
    available = pd.DataFrame({'EEG':masks[:,0]>0.5,'fMRI':masks[:,1]>0.5,'Blood':masks[:,3]>0.5,'Paired EEG–fMRI':(masks[:,0]>0.5)&(masks[:,1]>0.5)})
    counts = available.groupby(s2.split.to_numpy()).sum().T.reindex(columns=['train','val']).rename(columns={'train':'Training','val':'Validation'})
    counts.to_csv(out/'fig15_modality_availability_counts.csv')
    store.grouped(counts,'Modality availability by partition','fig15_modality_availability')


def eeg_segment(path, duration=8.0, max_channels=8):
    path = Path(path)
    if path.suffix.lower()=='.set':
        raw = mne.io.read_raw_eeglab(str(path),preload=False,verbose=False)
    elif path.suffix.lower()=='.vhdr':
        raw = mne.io.read_raw_brainvision(str(path),preload=False,verbose=False)
    else:
        raise ValueError(f'Unsupported EEG format: {path.suffix}')
    wanted = ['Fp1','Fp2','F3','F4','C3','C4','O1','O2']
    lookup = {c.lower():c for c in raw.ch_names}
    channels = [lookup[c.lower()] for c in wanted if c.lower() in lookup]
    if not channels:
        channels = [raw.ch_names[i] for i in mne.pick_types(raw.info,eeg=True)[:max_channels]]
    if not channels:
        raise ValueError(f'No EEG channels: {path}')
    data,t = raw.get_data(picks=channels[:max_channels],start=0,stop=min(raw.n_times,int(duration*raw.info['sfreq'])),return_times=True)
    raw.close()
    return t,data*1e6,channels[:max_channels]


def stacked_eeg(ax,t,data,channels,title):
    centered = data-np.nanmedian(data,axis=1,keepdims=True)
    amplitude = np.nanpercentile(np.abs(centered),98)
    spacing = max(1.0,2.4*amplitude)
    offsets = np.arange(len(channels))[::-1]*spacing
    for i,offset in enumerate(offsets):
        ax.plot(t,centered[i]+offset,linewidth=0.65)
    ax.set_yticks(offsets,channels)
    ax.set(xlabel='Time (s)',title=title)
    ax.grid(axis='x',alpha=0.15)


def plot_eeg_samples(s1,s2,store):
    fig,axes = plt.subplots(3,1,figsize=(10,8))
    for ax,(label,idx) in zip(axes,LABEL_MAP.items()):
        candidates = s1[s1.diagnosis==label].sort_values('participant_id')
        row = next((r for r in candidates.itertuples() if Path(str(r.eeg_path)).is_file()),None)
        if row is None:
            raise FileNotFoundError(f'Raw EEG sample unavailable: {label}')
        t,d,ch = eeg_segment(row.eeg_path)
        stacked_eeg(ax,t,d,ch,f'{label} — {row.participant_id}')
    fig.tight_layout()
    store.save(fig,'fig01_stage1_raw_eeg')
    path = next((p for sid in s2.participant_id.astype(str) if (p:=find_pearl_eeg(sid)) is not None),None)
    if path is None:
        raise FileNotFoundError('PEARL EEG sample unavailable.')
    t,d,ch = eeg_segment(path)
    fig,ax = plt.subplots(figsize=(10,4.5))
    stacked_eeg(ax,t,d,ch,f'PEARL-Neuro resting-state EEG — {path.parent.parent.name}')
    store.save(fig,'fig02_pearl_raw_eeg')


def display_volume(volume, xyz):
    x,y,z = xyz
    return [volume[:,:,z],volume[:,y,:],volume[x,:,:]]


def show_slice(ax,data,title=None):
    finite = data[np.isfinite(data)]
    positive = finite[finite>0]
    high = np.percentile(positive,99) if positive.size else 1
    ax.imshow(np.rot90(np.nan_to_num(data)),cmap='gray',vmin=0,vmax=max(high,1e-8))
    if title:
        ax.set_title(title)
    ax.axis('off')


def matched_fmri_sample(sid):
    raw_paths = sorted((PEARL/sid/'func').glob('*task-rest_dir-AP_bold.nii.gz'))
    if not raw_paths:
        raise FileNotFoundError(f'Raw resting-state fMRI missing for {sid}')
    processed = PEARL_FMRI/sid/f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz'
    raw = nib.load(str(raw_paths[0]))
    clean = nib.load(str(processed))
    processed_frame = clean.shape[-1]//2
    raw_frame = processed_frame+10
    if raw_frame >= raw.shape[-1]:
        raise ValueError('Raw and processed temporal dimensions are inconsistent.')
    raw_volume = np.asarray(raw.dataobj[...,raw_frame],dtype=np.float32)
    clean_volume = np.asarray(clean.dataobj[...,processed_frame],dtype=np.float32)
    center = (np.array(clean_volume.shape)-1)//2
    world = nib.affines.apply_affine(clean.affine,center)
    raw_xyz = np.rint(nib.affines.apply_affine(np.linalg.inv(raw.affine),world)).astype(int)
    raw_xyz = np.clip(raw_xyz,0,np.array(raw_volume.shape)-1)
    return display_volume(raw_volume,raw_xyz),display_volume(clean_volume,center)


def plot_fmri_samples(s2,store):
    available = [str(sid) for sid in sorted(s2.participant_id.astype(str)) if (PEARL_FMRI/str(sid)/f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz').is_file() and list((PEARL/str(sid)/'func').glob('*task-rest_dir-AP_bold.nii.gz'))]
    if not available:
        raise FileNotFoundError('No matched raw and processed fMRI acquisitions.')
    names = ['Axial','Coronal','Sagittal']
    raw,clean = matched_fmri_sample(available[0])
    fig,axes = plt.subplots(1,3,figsize=(9,3.4))
    for ax,img,title in zip(axes,raw,names):
        show_slice(ax,img,title)
    fig.suptitle(f'Representative resting-state fMRI — {available[0]}')
    store.save(fig,'fig03_raw_fmri')
    fig,axes = plt.subplots(2,3,figsize=(9,6))
    for i,images in enumerate([raw,clean]):
        for j,img in enumerate(images):
            show_slice(axes[i,j],img,f'{"Raw" if i==0 else "Processed"} — {names[j]}')
    fig.tight_layout()
    store.save(fig,'fig09_raw_vs_preprocessed_fmri')
    selected = available[:3]
    fig,axes = plt.subplots(len(selected),6,figsize=(13,3*len(selected)),squeeze=False)
    for i,sid in enumerate(selected):
        raw,clean = matched_fmri_sample(sid)
        for j,img in enumerate(raw+clean):
            show_slice(axes[i,j],img,f'{sid}\n{"Raw" if j<3 else "Processed"} {names[j%3]}')
    fig.tight_layout()
    store.save(fig,'fig10_multisubject_fmri_comparison')


def align_external_predictions(path,reference):
    df = pd.read_csv(path,dtype={'participant_id':str})
    required = {'participant_id','carrier_probability'}
    if not required.issubset(df.columns) or not df.participant_id.is_unique:
        raise ValueError(f'Prediction CSV must contain unique participant_id and carrier_probability: {path}')
    if set(df.participant_id)!=set(reference.participant_id):
        raise ValueError(f'Participant IDs do not match the Stage-2 validation partition: {path}')
    df = df.set_index('participant_id').loc[reference.participant_id]
    if 'true_label' in df and not np.array_equal(df.true_label.to_numpy(),reference.true_label.to_numpy()):
        raise ValueError(f'Target labels do not match: {path}')
    p = pd.to_numeric(df.carrier_probability,errors='raise').to_numpy()
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError(f'Invalid predicted probabilities: {path}')
    return p


def evaluate_baselines(directory,proposed,store,out):
    if directory is None:
        print('Baseline comparison skipped; supply actual participant-level baseline predictions.')
        return
    names = ['Accuracy','Precision','Recall','F1-score','Specificity','Balanced accuracy']
    rows = []
    for slug,label in BASELINES.items():
        path = directory/f'{slug}.csv'
        if not path.is_file():
            print(f'Baseline predictions unavailable: {path}')
            rows.append({'Model':label,**{name:np.nan for name in names}})
            continue
        p = align_external_predictions(path,proposed)
        metrics = binary_metrics(proposed.true_label,p)
        rows.append({'Model':label,**{name:100*metrics[name] for name in names}})
    metrics = binary_metrics(proposed.true_label,proposed.carrier_probability)
    rows.append({'Model':'Proposed Framework (FairLoRA)',**{name:100*metrics[name] for name in names}})
    table = pd.DataFrame(rows).set_index('Model')
    table.to_csv(out/'table_XIII_baseline_comparison_percent.csv')
    fig,ax = plt.subplots(figsize=(10,6))
    table[['Accuracy','F1-score','Balanced accuracy']].plot.barh(ax=ax,width=0.75)
    ax.set(xlabel='Performance (%)',xlim=(0,105),title='Multimodal model comparison')
    ax.legend(frameon=False)
    ax.grid(axis='x',alpha=0.2)
    fig.tight_layout()
    store.save(fig,'baseline_comparison')


def evaluate_fairness_ablation(checkpoint,proposed,frame,eeg,static,blood,masks,sex,age,device,store,out,age_threshold):
    if checkpoint is None:
        print('Fairness ablation skipped; supply a separately trained zero-regularization LoRA checkpoint.')
        return
    model = Stage2Model(static.shape[1],blood.shape[1])
    state = load_checkpoint(checkpoint,model,device)
    if state.get('fair_lambda') != 0.0:
        raise ValueError('Without-FairLoRA checkpoint must record fair_lambda=0.0.')
    if not np.isclose(float(state.get('age_threshold',np.nan)),age_threshold):
        raise ValueError('Without-FairLoRA age-group boundary differs from the original training split.')
    model.fusion.set_lora(True)
    pred = stage2_predictions(model,frame,eeg,static,blood,masks,sex,age,device)
    if not pred.participant_id.equals(proposed.participant_id):
        raise ValueError('Ablation participant order differs.')
    pred.to_csv(out/'without_fairlora_predictions.csv',index=False)
    rows = []
    for label,result in [('Without FairLoRA',pred),('With FairLoRA (Proposed)',proposed)]:
        gaps = fairness_table(result)
        rows.append({'Configuration':label,**{f'{attr} {metric}':gaps.loc[metric,attr] for attr in ['Sex','Age'] for metric in FAIRNESS_NAMES}})
    table = pd.DataFrame(rows).set_index('Configuration')
    table.to_csv(out/'table_XII_fairness_ablation.csv')
    store.grouped(table.T,'Fairness regularization ablation','fairness_ablation','Absolute fairness gap',3)
    del model
    gc.collect()
    if device.type=='cuda':
        torch.cuda.empty_cache()


def main():
    args = parse_arguments()
    mount_drive()
    args.output.mkdir(parents=True,exist_ok=True)
    store = FigureStore(args.output/'figures',args.dpi)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mne.set_log_level('ERROR')
    frame1 = pd.read_csv(SPLIT_DIR/'01_ds004504_all_with_split.csv',dtype={'participant_id':str})
    frame2,train_idx,val_idx,static,blood,masks,sex,age,age_threshold = prepare_stage2_tabular()
    validate_split(frame1)
    validate_split(frame2)
    pred1,epoch1 = stage1_predictions(frame1,args.stage1_checkpoint,device)
    plot_stage1(pred1,store,args.output)
    plot_history(args.stage1_history,epoch1,store,'fig21_stage1')
    plot_dataset_distributions(frame1,frame2,masks,store,args.output)
    if not args.skip_samples:
        plot_eeg_samples(frame1,frame2,store)
        plot_fmri_samples(frame2,store)
    val_frame = frame2.iloc[val_idx].reset_index(drop=True)
    val_static,val_blood,val_masks,val_sex,val_age = [x[val_idx].copy() for x in (static,blood,masks,sex,age)]
    model = Stage2Model(val_static.shape[1],val_blood.shape[1])
    state = load_checkpoint(args.stage2_checkpoint,model,device)
    if state.get('phase')!='fairlora':
        raise ValueError('Stage-2 checkpoint must be from the FairLoRA adaptation phase.')
    if not np.isclose(float(state.get('age_threshold',np.nan)),age_threshold):
        raise ValueError('Checkpoint age-group boundary differs from the training split.')
    model.fusion.set_lora(True)
    expected_masks = val_masks.copy()
    eeg = extract_eeg_features(val_frame,val_masks,device)
    if not np.array_equal(val_masks,expected_masks):
        raise RuntimeError('EEG availability changed after preprocessing; repair missing recordings before evaluation.')
    pred2 = stage2_predictions(model,val_frame,eeg,val_static,val_blood,val_masks,val_sex,val_age,device)
    plot_stage2(pred2,model,store,args.output)
    plot_history(args.stage2_history,state.get('epoch'),store,'fig22_stage2',10)
    evaluate_baselines(args.baseline_predictions,pred2,store,args.output)
    evaluate_fairness_ablation(args.without_fairlora_checkpoint,pred2,val_frame,eeg,val_static,val_blood,val_masks,val_sex,val_age,device,store,args.output,age_threshold)
    if not args.skip_gradcam:
        import stage2_training
        stage2_training.GRADCAM_RESULT_DIR = args.output/'GradCAM_fMRI'
        stage2_training.FIG_DIR = store.directory/'GradCAM_fMRI'
        generate_gradcam(model,val_frame,np.arange(len(val_frame)),eeg,val_static,val_blood,val_masks,device)
    provenance = {'stage1_checkpoint':str(args.stage1_checkpoint),'stage2_checkpoint':str(args.stage2_checkpoint),'stage1_selected_epoch':epoch1,'stage2_selected_epoch':state.get('epoch'),'stage2_age_threshold':age_threshold,'stage1_history':str(args.stage1_history) if args.stage1_history else None,'stage2_history':str(args.stage2_history) if args.stage2_history else None,'baseline_predictions_directory':str(args.baseline_predictions) if args.baseline_predictions else None,'without_fairlora_checkpoint':str(args.without_fairlora_checkpoint) if args.without_fairlora_checkpoint else None,'stage1_aggregation':'mean window softmax probabilities','stage2_decision_threshold':0.5,'fairness_definition':'score-based absolute mean probability gaps; EOdds=max(positive-class gap, negative-class gap)','metric_csv_units':'fractions unless filename specifies percent'}
    (args.output/'evaluation_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(f'Evaluation outputs saved to {args.output}')


if __name__=='__main__':
    main()
