import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

class CNNBonn(nn.Module):
    def __init__(self, n_classes=5, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv1d(1,   32, kernel_size=3, stride=1, padding=0, bias=True)
        self.bn1   = nn.BatchNorm1d(32, momentum=0.9)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(32,  64, kernel_size=5, stride=1, padding=0, bias=True)
        self.bn2   = nn.BatchNorm1d(64, momentum=0.9)
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=4)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=13, stride=1, padding=0, bias=True)
        self.bn3   = nn.BatchNorm1d(128, momentum=0.9)
        self.pool3 = nn.MaxPool1d(kernel_size=4, stride=4)

        self.conv4 = nn.Conv1d(128,256, kernel_size=17, stride=1, padding=0, bias=True)
        self.bn4   = nn.BatchNorm1d(256, momentum=0.9)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv1d(256,128, kernel_size=9, stride=1, padding=0, bias=True)
        self.bn5   = nn.BatchNorm1d(128, momentum=0.9)
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(128*23, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))      # (N,32,2047)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))      # (N,64,510)
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))      # (N,128,124)
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))      # (N,256,54)
        fmap = self.pool5(F.relu(self.bn5(self.conv5(x))))   # (N,128,23)
        flat = fmap.reshape(fmap.size(0), -1)                # 2944
        h = F.relu(self.fc1(flat))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits, fmap

def summarize_model():
    rows = [
        (1,  "1D Convolution", 'Filters=32, kernel_size=3, input_shape=(4097,1), stride=1, padding=valid', '(4095,32)', 128),
        (2,  "BatchNorm",      'Axis=2, momentum=0.9', '(4095,32)', 128),
        (3,  "Activation",     'ReLU', '(4095,32)', 0),
        (4,  "1D MaxPooling",  'Pool_size=2, stride=2, padding=valid', '(2047,32)', 0),
        (5,  "1D Convolution", 'Filters=64, kernel_size=5, stride=1, padding=valid', '(2043,64)', 10304),
        (6,  "BatchNorm",      'Axis=2, momentum=0.9', '(2043,64)', 256),
        (7,  "Activation",     'ReLU', '(2043,64)', 0),
        (8,  "1D MaxPooling",  'Pool_size=4, stride=4, padding=valid', '(510,64)', 0),
        (9,  "1D Convolution", 'Filters=128, kernel_size=13, stride=1, padding=valid', '(498,128)', 106624),
        (10, "BatchNorm",      'Axis=2, momentum=0.9', '(498,128)', 512),
        (11, "Activation",     'ReLU', '(498,128)', 0),
        (12, "1D MaxPooling",  'Pool_size=4, stride=4, padding=valid', '(124,128)', 0),
        (13, "1D Convolution", 'Filters=256, kernel_size=17, stride=1, padding=valid', '(108,256)', 557312),
        (14, "BatchNorm",      'Axis=2, momentum=0.9', '(108,256)', 1024),
        (15, "Activation",     'ReLU', '(108,256)', 0),
        (16, "1D MaxPooling",  'Pool_size=2, stride=2, padding=valid', '(54,256)', 0),
        (17, "1D Convolution", 'Filters=128, kernel_size=9, stride=1, padding=valid', '(46,128)', 295040),
        (18, "BatchNorm",      'Axis=2, momentum=0.9', '(46,128)', 512),
        (19, "Activation",     'ReLU', '(46,128)', 0),
        (20, "1D MaxPooling",  'Pool_size=2, stride=2, padding=valid', '(23,128)', 0),
        (21, "Flatten",        '-', '2,944', 0),
        (22, "Dense",          'Units=64, activation=ReLU, kernel_regularizer=L2(0.03)', '64', 188480),
        (23, "Dropout",        'Rate=0.4', '64', 0),
        (24, "Dense",          'Units=5, activation=softmax', '5', 325),
    ]
    return pd.DataFrame(rows, columns=["No","Layer name","Layer parameters","Output shape","Number of params"])
