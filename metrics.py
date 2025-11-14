import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score

def compute_metrics(y_true, y_pred, classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_classes = len(classes)

    acc = (y_true == y_pred).mean()

    if n_classes == 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        tn, fp, fn, tp = cm.ravel()
        sen = tp / (tp + fn + 1e-12)
        spf = tn / (tn + fp + 1e-12)
        ppv = tp / (tp + fp + 1e-12)
        npv = tn / (tn + fn + 1e-12)
        f1  = f1_score(y_true, y_pred, average="binary")
        mcc = matthews_corrcoef(y_true, y_pred)
    else:
        sen = recall_score(y_true, y_pred, average="macro")
        cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
        spfs, npvs = [], []
        for i in range(n_classes):
            tp = cm[i,i]
            fp = cm[:,i].sum() - tp
            fn = cm[i,:].sum() - tp
            tn = cm.sum() - tp - fp - fn
            spfs.append(tn / (tn + fp + 1e-12))
            npvs.append(tn / (tn + fn + 1e-12))
        spf = np.mean(spfs)
        ppv = precision_score(y_true, y_pred, average="macro", zero_division=0)
        npv = np.mean(npvs)
        f1  = f1_score(y_true, y_pred, average="macro")
        mcc = matthews_corrcoef(y_true, y_pred)

    return {
        "ACC": 100*acc,
        "SEN": 100*sen,
        "SPF": 100*spf,
        "PPV": 100*ppv,
        "NPV": 100*npv,
        "F1":  100*f1,
        "MCC": 100*mcc,
    }
