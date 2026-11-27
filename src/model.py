import torch
from torch import nn

class SmallCNN(nn.Module):
    def __init__(self,c1=16,c2=32,hidden=128,dropout_p=0.0):
        super().__init__()
        self.config=dict(c1=c1,c2=c2,hidden=hidden,dropout_p=dropout_p)
        self.conv1=nn.Conv2d(1,c1,3,padding=1)
        self.relu1=nn.ReLU()
        self.pool1=nn.MaxPool2d(2)
        self.conv2=nn.Conv2d(c1,c2,3,padding=1)
        self.relu2=nn.ReLU()
        self.pool2=nn.MaxPool2d(2)
        self.flatten=nn.Flatten(1)
        self.fc1=nn.Linear(c2*49,hidden)
        self.relu3=nn.ReLU()
        self.dropout=nn.Dropout(dropout_p)
        self.fc2=nn.Linear(hidden,10)
    def forward(self,x):
        x=self.pool1(self.relu1(self.conv1(x)))
        x=self.pool2(self.relu2(self.conv2(x)))
        return self.fc2(self.dropout(self.relu3(self.fc1(self.flatten(x)))))

def structure(m):
    c1,c2,h=m.conv1.out_channels,m.conv2.out_channels,m.fc1.out_features
    return dict(c1=c1,c2=c2,hidden=h,dropout_p=m.config['dropout_p'])

def macs(m):
    c1,c2,h=m.conv1.out_channels,m.conv2.out_channels,m.fc1.out_features
    return c1*28*28*9+c2*14*14*c1*9+c2*49*h+h*10
