#model template

import torch
import torch.nn as nn

#creates a model


class deep_class_0(nn.Module):              #just dense layers with metadata
    def __init__(self, input_size, num_classes, metadata_size, neurons, *, num_leads=12):
        super().__init__()
        
        n_size_0 = neurons['n_0']
        n_size_1 = neurons['n_1']
        #n_size_2 = neurons['n_2']
        #n_size_3 = neurons['n_3']
        
        self.flat = nn.Flatten()
        self.fct1 = nn.Linear(input_size * num_leads + metadata_size, n_size_0)  #length of sequences x number of sequences
        self.act1 = nn.ReLU()
        self.fct2 = nn.Linear(n_size_0, n_size_1)
        self.act2 = nn.ReLU()
        self.fct3 = nn.Linear(n_size_1, num_classes)
        
    def forward(self, x, y):
        #concatenate in metadata
        out = self.flat(x)
        out = torch.cat((out, y), dim=1)
        out = self.fct1(out)
        out = self.act1(out)
        out = self.fct2(out)
        out = self.act2(out)
        out = self.fct3(out)
        
        return out

class deep_class_1(nn.Module):              #just dense layers with metadata
    def __init__(self, input_size, num_classes, metadata_size, neurons, *, num_leads=12):
        super().__init__()
        
        n_size_0 = neurons['n_0']
        n_size_1 = neurons['n_1']
        n_size_2 = neurons['n_2']
        #n_size_3 = neurons['n_3']
        
        self.flat = nn.Flatten()
        self.fct1 = nn.Linear(input_size * num_leads + metadata_size, n_size_0)  #length of sequences x number of sequences
        self.act1 = nn.Softsign()
        self.fct2 = nn.Linear(n_size_0, n_size_1)
        self.act2 = nn.Softsign()
        self.fct3 = nn.Linear(n_size_1, n_size_2)
        self.act3 = nn.Softsign()
        self.fct4 = nn.Linear(n_size_2, num_classes)
        
    def forward(self, x, y):
        #concatenate in metadata
        out = self.flat(x)
        out = torch.cat((out, y), dim=1)
        out = self.fct1(out)
        out = self.act1(out)
        out = self.fct2(out)
        out = self.act2(out)
        out = self.fct3(out)
        out = self.act3(out)
        out = self.fct4(out)
        
        return out


class deep_class_2(nn.Module):              #just dense layers with metadata
    def __init__(self, input_size, num_classes, metadata_size, neurons, *, num_leads=12):
        super().__init__()
        
        n_size_0 = neurons['n_0']
        n_size_1 = neurons['n_1']
        #n_size_2 = neurons['n_2']
        #n_size_3 = neurons['n_3']
        
        self.flat = nn.Flatten()
        self.fct1 = nn.Linear(input_size * num_leads + metadata_size, n_size_0)  #length of sequences x number of sequences
        self.act1 = nn.Softsign()
        self.fct2 = nn.Linear(n_size_0, n_size_1)
        self.act2 = nn.ReLU()
        self.fct3 = nn.Linear(n_size_1, num_classes)
        
    def forward(self, x, y):
        #concatenate in metadata
        out = self.flat(x)
        out = torch.cat((out, y), dim=1)
        out = self.fct1(out)
        out = self.act1(out)
        out = self.fct2(out)
        out = self.act2(out)
        out = self.fct3(out)
        
        return out



class conv_class_0(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, *, num_leads=12):
        super().__init__()
        
        self.conv2s = nn.Conv2d(1, 16, kernel_size = 3, padding = 1)
        self.act1 = nn.Softsign()
        self.flat = nn.Flatten()
        self.fct1 = nn.Linear(16 * input_size * num_leads, 64)
        self.act2 = nn.Softsign()
        self.fct2 = nn.Linear(64, num_classes)
        
    def forward(self,x):
        out = self.conv2s(x)
        out = self.act1(out)
        out = self.flat(out)
        out = self.fct1(out)
        out = self.act2(out)
        out = self.fct2(out)
        
        return out
        

class conv_class_1(nn.Module):              #no pooling yet
    def __init__(self, input_size, hidden_size, num_layers, num_classes, *, num_leads=12):
        super().__init__()
        
        self.conv2a = nn.Conv2d(1, 16, kernel_size = 3, padding = 1)
        self.act1 = nn.Softsign()
        self.conv2b = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.act2 = nn.Softsign()
        self.flat = nn.Flatten()
        self.fct1 = nn.Linear(32 * input_size * num_leads, 64)
        self.act3 = nn.Softsign()
        self.fct2 = nn.Linear(64, num_classes)
        
    def forward(self,x):
        out = self.conv2a(x)
        out = self.act1(out)
        out = self.conv2b(out)
        out = self.act2(out)
        out = self.flat(out)
        out = self.fct1(out)
        out = self.act3(out)
        out = self.fct2(out)
        
        return out
        
class conv_class_2(nn.Module):              #pooling
    def __init__(self, input_size, hidden_size, num_layers, num_classes, *, num_leads=12):
        super().__init__()
        
        self.conv2a = nn.Conv2d(1, 16, kernel_size = 3, padding = 1)
        self.act1 = nn.Softsign()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2b = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.act2 = nn.Softsign()
        self.pool2 = nn.MaxPool2d(2)
        self.flat = nn.Flatten()
        if num_leads < 4:
            raise ValueError("Two pooling layers require at least four leads")
        self.fct1 = nn.Linear(32 * (input_size // 4) * (num_leads // 4), 64)
        self.act3 = nn.Softsign()
        self.fct2 = nn.Linear(64, num_classes)
        
    def forward(self,x):
        out = self.conv2a(x)
        out = self.act1(out)
        out = self.pool1(out)
        out = self.conv2b(out)
        out = self.act2(out)
        out = self.pool2(out)
        out = self.flat(out)
        out = self.fct1(out)
        out = self.act3(out)
        out = self.fct2(out)
        
        return out
        
class conv_class_3(nn.Module):              #pooling with metadata
    def __init__(self, input_size, num_classes, metadata_size, *, num_leads=12):
        super().__init__()
        
        self.conv2a = nn.Conv2d(1, 16, kernel_size = 3, padding = 1)
        self.act1 = nn.Softsign()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2b = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.act2 = nn.Softsign()
        self.pool2 = nn.MaxPool2d(2)
        self.flat = nn.Flatten()
        if num_leads < 4:
            raise ValueError("Two pooling layers require at least four leads")
        self.fct1 = nn.Linear(32 * (input_size // 4) * (num_leads // 4) + metadata_size, 64)
        self.act3 = nn.Softsign()
        self.fct2 = nn.Linear(64, num_classes)
        
    def forward(self, x, y):
        out = self.conv2a(x)
        out = self.act1(out)
        out = self.pool1(out)
        out = self.conv2b(out)
        out = self.act2(out)
        out = self.pool2(out)
        out = self.flat(out)
        
        #concatenate in metadata
        out = torch.cat((out, y), dim=1)
        
        out = self.fct1(out)
        out = self.act3(out)
        out = self.fct2(out)
        
        return out

class conv_class_4(nn.Module):              #pooling with metadata
    def __init__(self, input_size, num_classes, metadata_size, neurons, *, num_leads=12):
        super().__init__()
        
        n_size_0 = neurons['n_0']
        n_size_1 = neurons['n_1']
        #n_size_2 = neurons['n_2']
        #n_size_3 = neurons['n_3']
        
        
        self.conv2a = nn.Conv2d(1, 16, kernel_size = 3, padding = 1)
        self.act1 = nn.Softsign()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2b = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.act2 = nn.Softsign()
        self.pool2 = nn.MaxPool2d(2)
        self.flat = nn.Flatten()
        if num_leads < 4:
            raise ValueError("Two pooling layers require at least four leads")
        self.fct1 = nn.Linear(32 * (input_size // 4) * (num_leads // 4) + metadata_size, n_size_0)
        self.act3 = nn.Softsign()
        self.fct2 = nn.Linear(n_size_0, n_size_1)
        self.act4 = nn.Softsign()
        self.fct3 = nn.Linear(n_size_1, num_classes)
        
    def forward(self, x, y):
        out = self.conv2a(x)
        out = self.act1(out)
        out = self.pool1(out)
        out = self.conv2b(out)
        out = self.act2(out)
        out = self.pool2(out)
        out = self.flat(out)
        
        #concatenate in metadata
        out = torch.cat((out, y), dim=1)
        
        out = self.fct1(out)
        out = self.act3(out)
        out = self.fct2(out)
        out = self.act4(out)
        out = self.fct3(out)
        
        return out
        