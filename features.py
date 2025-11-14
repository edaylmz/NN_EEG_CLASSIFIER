import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA

@torch.no_grad()
def extract_feature_map(model, X_np, device, batch_size=64):
    model.eval()
    X = torch.from_numpy(X_np).float().unsqueeze(1)  # (N,1,4097)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)
    fm_list = []
    for (xb,) in loader:
        xb = xb.to(device)
        _, fmap = model(xb)
        fm_list.append(fmap.detach().cpu().numpy())
    fmap_all = np.concatenate(fm_list, axis=0)  # (N,128,23)
    return np.transpose(fmap_all, (0,2,1))      # (N,23,128)

class ChannelWisePCA:
    def __init__(self, n_components=1):
        assert n_components == 1
        self.n_components = n_components
        self.pcas = None

    def fit(self, fmap_train):
        N, T, C = fmap_train.shape
        self.pcas = []
        for c in range(C):
            Xc = fmap_train[:,:,c]  # (N,T)
            p = PCA(n_components=1, svd_solver="full", random_state=42)
            p.fit(Xc)
            self.pcas.append(p)
        return self

    def transform(self, fmap):
        N, T, C = fmap.shape
        out = np.zeros((N, C), dtype=np.float32)
        for c in range(C):
            Xc = fmap[:,:,c]
            out[:,c] = self.pcas[c].transform(Xc).reshape(-1)
        return out
