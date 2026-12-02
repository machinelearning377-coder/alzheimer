import gc
import os
from pathlib import Path
from dataset_download import ROOT, EEG_ADFTD, PEARL, ensure_packages, mount_drive
ensure_packages({'numpy': 'numpy', 'pandas': 'pandas', 'mne': 'mne>=1.7', 'nibabel': 'nibabel>=5.2', 'nilearn': 'nilearn>=0.11', 'scipy': 'scipy>=1.10', 'tqdm': 'tqdm', 'sklearn': 'scikit-learn', 'iterstrat': 'iterative-stratification'})
import numpy as np
import pandas as pd
import mne
import nibabel as nib
from scipy.ndimage import gaussian_filter
from nilearn.image import resample_img
from sklearn.model_selection import StratifiedShuffleSplit
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from tqdm.auto import tqdm
DS1 = EEG_ADFTD
DERIV_ROOT = DS1 / 'derivatives'
PEARL_FMRI = ROOT / '01_data/preprocessed/02_PEARL_fMRI_4D_light_3mm'
SPLIT_DIR = ROOT / '04_splits'
QC = ROOT / '02_audits/fMRI_4D_light_3mm'
EEG_CACHE = ROOT / '01_data/preprocessed/stage1_eeg_windows'
SEED = 42
VAL_FRAC = 0.2
DROP = 10
TARGET_MM = 3.0
SHARP_ALPHA = 0.06
SHARP_SIGMA = 0.45
TARGET_MEDIAN = 1000.0
EEG_FS = 250
EEG_WINDOW = 2500
EEG_MAX_WINDOWS = 24
FMRI_TIMEPOINTS = 12
FMRI_INDICES = np.linspace(0, 549, FMRI_TIMEPOINTS).astype(int)
TARGET_FS = 250
WINDOW_SEC = 10
STEP_SEC = 5
WINDOW_SIZE = TARGET_FS * WINDOW_SEC
STEP_SIZE = TARGET_FS * STEP_SEC
EDGE_CROP_SEC = 30
CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
LABEL_MAP = {"Alzheimer's disease": 0, 'Frontotemporal dementia': 1, 'Healthy control': 2}

def clean_text(series):
    return series.astype('string').str.strip().replace({'': pd.NA, 'nan': pd.NA, 'n/a': pd.NA})

def sid_from_path(p):
    return next((x for x in Path(p).parts if x.startswith('sub-')))

def target_affine(img, mm=3.0):
    affine = img.affine.copy()
    for axis in range(3):
        vec = affine[:3, axis]
        norm = np.linalg.norm(vec)
        if norm > 0:
            affine[:3, axis] = vec / norm * mm
    return affine

def preprocess_fmri():
    PEARL_FMRI.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    files = sorted(PEARL.glob('sub-*/func/*task-rest_dir-AP_bold.nii.gz'))
    if len(files) != 69:
        raise RuntimeError(f'Expected 69 resting-state AP fMRI acquisitions, found {len(files)}.')
    manifest_file = QC / 'fast_light_3mm_manifest.csv'
    records = []
    for path in tqdm(files, desc='3-mm 4D fMRI preprocessing', unit='subject'):
        sid = sid_from_path(path)
        directory = PEARL_FMRI / sid
        directory.mkdir(parents=True, exist_ok=True)
        final_file = directory / f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz'
        mean_file = directory / f'{sid}_meanBOLD_light4D_3mm.nii.gz'
        if final_file.exists() and mean_file.exists():
            try:
                if nib.load(str(final_file)).shape == (73, 73, 49, 550):
                    records.append({'participant_id': sid, 'status': 'complete', 'output_file': str(final_file)})
                    pd.DataFrame(records).to_csv(manifest_file, index=False)
                    continue
            except (OSError, ValueError, nib.filebasedimages.ImageFileError):
                pass
        img = nib.load(str(path))
        if len(img.shape) != 4 or img.shape[3] != 560:
            raise ValueError(f'Unexpected raw fMRI dimensions for {sid}: {img.shape}')
        trimmed = img.slicer[..., DROP:]
        resampled = resample_img(trimmed, target_affine=target_affine(trimmed, TARGET_MM), interpolation='continuous', force_resample=True, copy_header=True)
        data = np.asarray(resampled.dataobj, dtype=np.float32)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        if data.shape != (73, 73, 49, 550):
            raise ValueError(f'Unexpected resampled dimensions for {sid}: {data.shape}')
        mean_before = data.mean(axis=3, dtype=np.float32)
        positive = mean_before[mean_before > 0]
        median_intensity = float(np.median(positive)) if positive.size else 0.0
        if not np.isfinite(median_intensity) or median_intensity <= 0:
            raise ValueError(f'Invalid median signal intensity for {sid}')
        scale = TARGET_MEDIAN / median_intensity
        data *= np.float32(scale)
        blurred = gaussian_filter(data, sigma=(SHARP_SIGMA, SHARP_SIGMA, SHARP_SIGMA, 0), mode='nearest')
        data = np.maximum(data + SHARP_ALPHA * (data - blurred), 0).astype(np.float32)
        del blurred
        out_img = nib.Nifti1Image(data, resampled.affine, resampled.header)
        out_img.set_data_dtype(np.float32)
        temporary = directory / f'{sid}_writing.nii.gz'
        nib.save(out_img, str(temporary))
        temporary.replace(final_file)
        mean_after = data.mean(axis=3, dtype=np.float32)
        nib.save(nib.Nifti1Image(mean_after, resampled.affine), str(mean_file))
        records.append({'participant_id': sid, 'status': 'complete', 'original_shape': str(img.shape), 'output_shape': str(data.shape), 'retained_volumes': data.shape[3], 'target_mm': TARGET_MM, 'scale_factor': scale, 'sharpen_alpha': SHARP_ALPHA, 'output_file': str(final_file)})
        pd.DataFrame(records).to_csv(manifest_file, index=False)
        del img, trimmed, resampled, data, mean_before, mean_after, out_img, positive
        gc.collect()

def create_participant_splits():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    d1 = pd.read_csv(DS1 / 'participants.tsv', sep='\t')
    pid1 = 'participant_id'
    group_col = next((c for c in d1.columns if c.lower() == 'group'))
    d1[pid1] = clean_text(d1[pid1])
    d1[group_col] = clean_text(d1[group_col])
    label_map = {'A': "Alzheimer's disease", 'F': 'Frontotemporal dementia', 'C': 'Healthy control'}
    d1['diagnosis'] = d1[group_col].map(label_map)
    if d1['diagnosis'].isna().any():
        raise ValueError('Unknown diagnostic label detected in ds004504.')

    def ds1_eeg_path(sid):
        files = sorted((DS1 / sid / 'eeg').glob('*task-eyesclosed*_eeg.set'))
        if not files:
            files = sorted((DS1 / sid / 'eeg').glob('*.set'))
        return str(files[0]) if files else ''
    d1['eeg_path'] = [ds1_eeg_path(sid) for sid in d1[pid1]]
    if (d1['eeg_path'] == '').any():
        raise RuntimeError('Some ds004504 subjects do not have EEG files.')
    n_val1 = round(len(d1) * VAL_FRAC)
    splitter1 = StratifiedShuffleSplit(n_splits=1, test_size=n_val1, random_state=SEED)
    train_idx, val_idx = next(splitter1.split(d1, d1['diagnosis']))
    d1['split'] = ''
    d1.loc[train_idx, 'split'] = 'train'
    d1.loc[val_idx, 'split'] = 'val'
    train1 = d1[d1['split'] == 'train'].copy()
    val1 = d1[d1['split'] == 'val'].copy()
    assert set(train1[pid1]).isdisjoint(set(val1[pid1]))
    assert len(train1) + len(val1) == len(d1)
    p = pd.read_csv(PEARL / 'participants.tsv', sep='\t', na_values=['n/a', 'NA', 'NaN', 'nan'])
    pid2 = 'participant_id'
    for c in p.select_dtypes(include=['object', 'string']).columns:
        p[c] = clean_text(p[c])
    eeg_subjects = set()
    for f in PEARL.glob('sub-*/eeg/*task-rest*_eeg.vhdr'):
        eeg_subjects.add(f.parent.parent.name)
    fmri_subjects = set()
    for f in PEARL_FMRI.glob('sub-*/sub-*_task-rest_dir-AP_light4D_3mm.nii.gz'):
        fmri_subjects.add(f.parent.name)
    p['EEG'] = p[pid2].isin(eeg_subjects)
    p['fMRI'] = p[pid2].isin(fmri_subjects)
    blood_cols = ['leukocytes', 'erythrocytes', 'hemoglobin', 'hematocrit', 'MCV', 'MCH', 'MCHC', 'RDW-CV', 'platelets', 'PDW', 'MPV', 'P-LCR', 'neutrophils', 'lymphocytes', 'monocytes', 'eosinophils', 'basophils', 'neutrophils_%', 'lymphocytes_%', 'monocytes_%', 'eosinophils_%', 'basophils_%', 'total_cholesterol', 'cholesterol_HDL', 'non-HDL_cholesterol', 'LDL_cholesterol', 'triglycerides', 'HSV_r']
    blood_cols = [c for c in blood_cols if c in p.columns]
    p['Blood'] = p[blood_cols].notna().any(axis=1)
    for c in ['APOE_rs429358', 'APOE_rs7412', 'APOE_haplotype', 'PICALM_rs3851179']:
        p[c] = clean_text(p[c])
    if p['APOE_haplotype'].isna().any():
        raise ValueError('Missing APOE haplotype in the target cohort.')
    p['APOE_e4_dose'] = p['APOE_haplotype'].fillna('').str.lower().str.count('e4').astype(int)
    p['APOE_e4_carrier'] = p['APOE_e4_dose'] >= 1

    def modality_pattern(row):
        if row['EEG'] and row['fMRI'] and row['Blood']:
            return 'EEG + fMRI + Blood'
        if row['EEG'] and row['fMRI']:
            return 'EEG + fMRI'
        if row['EEG'] and row['Blood']:
            return 'EEG + Blood'
        if row['fMRI'] and row['Blood']:
            return 'fMRI + Blood'
        if row['EEG']:
            return 'EEG only'
        if row['fMRI']:
            return 'fMRI only'
        if row['Blood']:
            return 'Blood only'
        return 'Metadata only'
    p['modality_pattern'] = p.apply(modality_pattern, axis=1)

    def pearl_eeg_path(sid):
        fs = sorted((PEARL / sid / 'eeg').glob('*task-rest*_eeg.vhdr'))
        return str(fs[0]) if fs else ''

    def pearl_fmri_path(sid):
        f = PEARL_FMRI / sid / f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz'
        return str(f) if f.exists() else ''
    p['eeg_path'] = [pearl_eeg_path(sid) for sid in p[pid2]]
    p['fmri_4d_path'] = [pearl_fmri_path(sid) for sid in p[pid2]]
    if 'age' in p.columns:
        p['age_bin'] = pd.qcut(p['age'], q=3, duplicates='drop').astype(str)
    else:
        p['age_bin'] = 'NA'
    base_binary = pd.DataFrame({'EEG': p['EEG'].astype(int), 'fMRI': p['fMRI'].astype(int), 'Blood': p['Blood'].astype(int), 'APOE_e4_carrier': p['APOE_e4_carrier'].astype(int)})
    categorical_for_balance = ['modality_pattern', 'PICALM_rs3851179', 'dementia_history_parents', 'sex', 'age_bin']
    categorical_for_balance = [c for c in categorical_for_balance if c in p.columns]
    onehot = pd.get_dummies(p[categorical_for_balance].astype(str), prefix=categorical_for_balance, dtype=int)
    Y = pd.concat([base_binary.reset_index(drop=True), onehot.reset_index(drop=True)], axis=1)
    Y = Y.loc[:, Y.nunique() > 1]
    n_val2 = round(len(p) * VAL_FRAC)
    splitter2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=n_val2 / len(p), random_state=SEED)
    train_idx2, val_idx2 = next(splitter2.split(np.zeros((len(p), 1)), Y.values))
    p['split'] = ''
    p.loc[train_idx2, 'split'] = 'train'
    p.loc[val_idx2, 'split'] = 'val'
    train2 = p[p['split'] == 'train'].copy()
    val2 = p[p['split'] == 'val'].copy()
    assert set(train2[pid2]).isdisjoint(set(val2[pid2]))
    assert len(train2) + len(val2) == len(p)
    if (len(train1), len(val1), len(train2), len(val2)) != (70, 18, 151, 41):
        raise RuntimeError('Participant split differs from the manuscript; inspect dataset version and stratification package.')
    if train1['diagnosis'].value_counts().to_dict() != {"Alzheimer's disease": 29, 'Frontotemporal dementia': 18, 'Healthy control': 23}:
        raise RuntimeError('Unexpected Stage-1 diagnostic distribution.')
    if (int(train2['APOE_e4_carrier'].sum()), int(val2['APOE_e4_carrier'].sum())) != (41, 10):
        raise RuntimeError('Unexpected Stage-2 carrier distribution.')
    expected_modalities = {'EEG': (63, 15), 'fMRI': (56, 13), 'Blood': (62, 14)}
    for column, counts in expected_modalities.items():
        if (int(train2[column].sum()), int(val2[column].sum())) != counts:
            raise RuntimeError(f"Unexpected {column} distribution; check downloaded data and dataset split.")
    for name, frame in [('01_ds004504_train.csv', train1), ('01_ds004504_val.csv', val1), ('01_ds004504_all_with_split.csv', d1), ('02_PEARL_train.csv', train2), ('02_PEARL_val.csv', val2), ('02_PEARL_all_with_split.csv', p)]:
        destination = SPLIT_DIR / name
        if destination.exists():
            existing = pd.read_csv(destination)
            if not existing[['participant_id', 'split']].astype(str).equals(frame[['participant_id', 'split']].astype(str).reset_index(drop=True)):
                raise RuntimeError(f"Existing split differs: {destination}. Preserve the original or use a separate FAIRLORA_ROOT.")
        else:
            frame.to_csv(destination, index=False)
    return (d1, p)

def find_clean_eeg(sid):
    subject_dir = DERIV_ROOT / sid
    if not subject_dir.exists():
        return None
    files = sorted(subject_dir.rglob('*.set'))
    preferred = [f for f in files if 'eyesclosed' in f.name.lower()]
    if preferred:
        return preferred[0]
    if files:
        return files[0]
    return None

def load_subject_windows(sid, label):
    eeg_file = find_clean_eeg(sid)
    if eeg_file is None:
        raise FileNotFoundError(f'No derivative EEG found for {sid}')
    raw = mne.io.read_raw_eeglab(str(eeg_file), preload=True, verbose=False)
    rename = {ch: ch.strip() for ch in raw.ch_names if ch != ch.strip()}
    if rename:
        raw.rename_channels(rename)
    missing_channels = [ch for ch in CHANNELS if ch not in raw.ch_names]
    if missing_channels:
        raise RuntimeError(f'{sid}: missing channels {missing_channels}')
    raw.pick(CHANNELS)
    raw.reorder_channels(CHANNELS)
    duration = raw.n_times / raw.info['sfreq']
    if duration > 2 * EDGE_CROP_SEC + WINDOW_SEC:
        raw.crop(tmin=EDGE_CROP_SEC, tmax=duration - EDGE_CROP_SEC, include_tmax=False)
    if abs(raw.info['sfreq'] - TARGET_FS) > 0.1:
        raw.resample(TARGET_FS, npad='auto', verbose=False)
    signal = raw.get_data(reject_by_annotation='NaN').astype(np.float32)
    raw.close()
    windows = []
    for start in range(0, signal.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
        stop = start + WINDOW_SIZE
        x = signal[:, start:stop]
        if not np.isfinite(x).all():
            continue
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        if np.any(std < 1e-10):
            continue
        x = (x - mean) / (std + 1e-06)
        windows.append(x.astype(np.float16))
    del signal
    gc.collect()
    if len(windows) == 0:
        raise RuntimeError(f'{sid}: no valid windows.')
    X = np.stack(windows, axis=0)
    y = np.full(len(X), label, dtype=np.int64)
    return (X, y)
CANONICAL_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
CHANNEL_ALIASES = {'Fp1': ['Fp1'], 'Fp2': ['Fp2'], 'F7': ['F7'], 'F3': ['F3'], 'Fz': ['Fz'], 'F4': ['F4'], 'F8': ['F8'], 'T3': ['T3', 'T7'], 'C3': ['C3'], 'Cz': ['Cz'], 'C4': ['C4'], 'T4': ['T4', 'T8'], 'T5': ['T5', 'P7'], 'P3': ['P3'], 'Pz': ['Pz'], 'P4': ['P4'], 'T6': ['T6', 'P8'], 'O1': ['O1'], 'O2': ['O2']}

def find_pearl_eeg(sid):
    files = sorted((PEARL / sid / 'eeg').glob('*task-rest*_eeg.vhdr'))
    return files[0] if files else None

def resolve_channels(available):
    lookup = {c.strip().lower(): c for c in available}
    ordered = []
    for canonical in CANONICAL_CHANNELS:
        chosen = None
        for candidate in CHANNEL_ALIASES[canonical]:
            key = candidate.lower()
            if key in lookup:
                chosen = lookup[key]
                break
        if chosen is None:
            raise RuntimeError(f'Missing required EEG channel {canonical}')
        ordered.append(chosen)

def load_pearl_windows(sid):
    path = find_pearl_eeg(sid)
    if path is None:
        return None
    raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose=False)
    ordered = resolve_channels(raw.ch_names)
    raw.pick(ordered)
    raw.reorder_channels(ordered)
    duration = raw.n_times / raw.info['sfreq']
    if duration > 70:
        raw.crop(tmin=30, tmax=duration - 30, include_tmax=False)
    if abs(raw.info['sfreq'] - EEG_FS) > 0.1:
        raw.resample(EEG_FS, npad='auto', verbose=False)
    signal = raw.get_data(reject_by_annotation='NaN').astype(np.float32)
    raw.close()
    starts = []
    for start in range(0, signal.shape[1] - EEG_WINDOW + 1, EEG_WINDOW // 2):
        x = signal[:, start:start + EEG_WINDOW]
        if np.isfinite(x).all():
            starts.append(start)
    if not starts:
        return None
    if len(starts) > EEG_MAX_WINDOWS:
        idx = np.linspace(0, len(starts) - 1, EEG_MAX_WINDOWS).astype(int)
        starts = [starts[i] for i in idx]
    windows = []
    for start in starts:
        x = signal[:, start:start + EEG_WINDOW]
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        if np.any(std < 1e-10):
            continue
        x = (x - mean) / (std + 1e-06)
        windows.append(x)
    del signal
    gc.collect()
    if not windows:
        return None
    return np.stack(windows).astype(np.float32)

def prepare_stage1_cache():
    EEG_CACHE.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SPLIT_DIR / '01_ds004504_all_with_split.csv')
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc='Stage-1 EEG preprocessing', unit='subject'):
        sid = str(row['participant_id'])
        label = LABEL_MAP[row['diagnosis']]
        destination = EEG_CACHE / f'{sid}.npz'
        if destination.exists():
            try:
                with np.load(destination, allow_pickle=False) as cache:
                    if cache['X'].ndim == 3 and cache['X'].shape[1:] == (19, 2500) and (len(cache['X']) == len(cache['y'])) and (len(cache['y']) > 0) and np.all(cache['y'] == label):
                        continue
            except (ValueError, OSError, KeyError):
                pass
        X, y = load_subject_windows(sid, label)
        temporary = EEG_CACHE / f'{sid}.writing.npz'
        np.savez(temporary, X=X, y=y)
        temporary.replace(destination)
        del X, y
        gc.collect()

def prepare_stage2_tabular():
    SPLIT_FILE = SPLIT_DIR / '02_PEARL_all_with_split.csv'
    df = pd.read_csv(SPLIT_FILE, na_values=['n/a', 'NA', 'NaN', 'nan', ''])
    df['participant_id'] = df['participant_id'].astype(str).str.strip()
    for col in ['APOE_haplotype', 'PICALM_rs3851179', 'dementia_history_parents', 'sex']:
        if col in df.columns:
            df[col] = df[col].astype('string').str.strip()
    df['target'] = df['APOE_haplotype'].fillna('').str.lower().str.contains('e4').astype(int)
    train_idx = np.where(df['split'].values == 'train')[0]
    val_idx = np.where(df['split'].values == 'val')[0]
    assert set(df.iloc[train_idx]['participant_id']).isdisjoint(set(df.iloc[val_idx]['participant_id']))

    def parse_bool(series):
        return series.astype(str).str.lower().isin(['true', '1', '1.0']).astype(np.float32).values
    eeg_available = parse_bool(df['EEG'])
    fmri_available = parse_bool(df['fMRI'])
    blood_available = parse_bool(df['Blood'])
    static_available = np.ones(len(df), dtype=np.float32)
    modality_mask = np.stack([eeg_available, fmri_available, static_available, blood_available], axis=1).astype(np.float32)
    train_sexes = sorted(df.iloc[train_idx]['sex'].dropna().astype(str).unique())
    sex_map = {value: idx for idx, value in enumerate(train_sexes)}
    sex_group = df['sex'].astype(str).map(sex_map).fillna(-1).astype(int).values
    age_numeric = pd.to_numeric(df['age'], errors='coerce')
    AGE_THRESHOLD = float(age_numeric.iloc[train_idx].median())
    age_group = (age_numeric >= AGE_THRESHOLD).astype(int).values
    cognitive_cols = [c for c in ['BDI', 'RPM'] + [f'CVLT_{i}' for i in range(1, 14)] if c in df.columns]
    static_numeric_cols = [c for c in ['age', 'education'] + cognitive_cols if c in df.columns]
    blood_candidates = ['leukocytes', 'erythrocytes', 'hemoglobin', 'hematocrit', 'MCV', 'MCH', 'MCHC', 'RDW-CV', 'platelets', 'PDW', 'MPV', 'P-LCR', 'neutrophils', 'lymphocytes', 'monocytes', 'eosinophils', 'basophils', 'neutrophils_%', 'lymphocytes_%', 'monocytes_%', 'eosinophils_%', 'basophils_%', 'total_cholesterol', 'cholesterol_HDL', 'non-HDL_cholesterol', 'LDL_cholesterol', 'triglycerides', 'HSV_r']
    blood_cols = [c for c in blood_candidates if c in df.columns]

    def standardize_using_train(dataframe, columns):
        X = dataframe[columns].apply(pd.to_numeric, errors='coerce')
        train_X = X.iloc[train_idx]
        mean = train_X.mean()
        std = train_X.std().replace(0, 1).fillna(1)
        X = (X - mean) / std
        X = X.fillna(0)
        return (X.values.astype(np.float32), mean, std)
    static_numeric, _, _ = standardize_using_train(df, static_numeric_cols)
    blood_features, _, _ = standardize_using_train(df, blood_cols)

    def onehot_from_train(dataframe, column):
        categories = sorted(dataframe.iloc[train_idx][column].dropna().astype(str).str.strip().unique())
        values = dataframe[column].astype(str).str.strip()
        matrix = np.zeros((len(dataframe), len(categories)), dtype=np.float32)
        for j, category in enumerate(categories):
            matrix[:, j] = (values == category).astype(np.float32)
        return (matrix, categories)
    picalm_onehot, picalm_categories = onehot_from_train(df, 'PICALM_rs3851179')
    history_onehot, history_categories = onehot_from_train(df, 'dementia_history_parents')
    static_features = np.concatenate([static_numeric, picalm_onehot, history_onehot], axis=1).astype(np.float32)
    print(f'\nStatic feature dimension : {static_features.shape[1]}')
    print(f'Blood feature dimension  : {blood_features.shape[1]}')
    forbidden = ['APOE_rs429358', 'APOE_rs7412', 'APOE_haplotype']
    used_columns = static_numeric_cols + blood_cols + ['PICALM_rs3851179', 'dementia_history_parents']
    leak = set(forbidden) & set(used_columns)
    if leak:
        raise RuntimeError(f'APOE target leakage detected: {leak}')
    if static_features.shape[1] != 23 or blood_features.shape[1] != 28:
        raise RuntimeError('Structured input dimensionality differs from the manuscript.')
    return (df, train_idx, val_idx, static_features, blood_features, modality_mask, sex_group, age_group, AGE_THRESHOLD)

def load_fmri_clip(sid):
    path = PEARL_FMRI / sid / f'{sid}_task-rest_dir-AP_light4D_3mm.nii.gz'
    img = nib.load(str(path))
    if img.shape != (73, 73, 49, 550):
        raise ValueError(f'Unexpected fMRI dimensions for {sid}: {img.shape}')
    full = img.get_fdata(dtype=np.float32)
    clip = np.transpose(full[..., FMRI_INDICES], (3, 2, 1, 0))
    clip = np.clip(clip / 1000.0, 0, 5).astype(np.float32)
    del full
    img.uncache()
    return (img, clip)

def main():
    mount_drive()
    mne.set_log_level('ERROR')
    preprocess_fmri()
    create_participant_splits()
    prepare_stage1_cache()
    prepare_stage2_tabular()
if __name__ == '__main__':
    main()
