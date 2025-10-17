
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=1)   # 32->28
        self.pool1 = nn.MaxPool2d(2, 2)                          # 28->14
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1)  # 14->10
        self.pool2 = nn.MaxPool2d(2, 2)                          # 10->5
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1)  # 5->3
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 3 * 3, 500)
        self.fc2 = nn.Linear(500, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = x.flatten(start_dim=1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)           # do NOT softmax here
        return logits                  # CrossEntropyLoss expects logits
