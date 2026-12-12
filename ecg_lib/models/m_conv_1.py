#model template

import torch
import torch.nn as nn

#creates a model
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
    def __init__(self, input_size, hidden_size, num_layers, num_classes, metadata_size, *, num_leads=12):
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
        