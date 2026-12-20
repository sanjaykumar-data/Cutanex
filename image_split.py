"""Deterministic patient-separated training, validation and final test folds."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

def separate(frame):
    if frame[['patient_id','label','image_path']].isna().any().any():
        raise ValueError("Missing manifest values")
    for col in ['patient_id','label','image_path']:
        if (frame[col].str.strip() == '').any() or (frame[col].str.strip()!=frame[col]).any():
            raise ValueError("Empty or untrimmed manifest fields")
    groups = frame.patient_id
    if groups.nunique() < 10 or frame.groupby('label').patient_id.nunique().min()<3:
        raise ValueError("Need at least ten groups and three patients per class")
    labels = set(frame.label)
    folds = StratifiedGroupKFold(5,shuffle=True,random_state=42)
    parts = [i for _,i in folds.split(frame,frame.label,groups)]
    for test in range(5):
        for valid in range(5):
            if test == valid:
                continue
            train = np.concatenate([x for i,x in enumerate(parts) if i not in (test,valid)])
            split = train,parts[valid],parts[test]
            if all(set(frame.iloc[x].label)==labels for x in split):
                seen=set()
                for x in split:
                    patients=set(groups.iloc[x])
                    if seen & patients:
                        raise ValueError("Patient overlap")
                    seen.update(patients)
                return split
    raise ValueError("Cannot represent all classes in separate folds. Supply more patient groups.")
