import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
df.to_csv("breast_cancer.csv", index=False)
X = StandardScaler().fit_transform(df.drop("target", axis=1))
y = df["target"].values
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, index):
        return self.X[index], self.y[index]
dataset = CsvDataset(X, y)
print("Dataset Length:", len(dataset))
print("Sample Shape:", dataset[0][0].shape)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(
    dataset, [train_size, val_size]
)
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)
val_loader = DataLoader(
    val_dataset, batch_size=32
)
print("Train Size:", len(train_dataset))
print("Validation Size:", len(val_dataset))
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)
model = MLP()
print("Params:", sum(p.numel() for p in model.parameters()))
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
best_accuracy = 0
patience = 5
counter = 0
for epoch in range(40):
    model.train()
    for inputs, labels in train_loader:
        labels = labels.unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            predictions = (outputs >= 0.5).float()
            correct += (predictions.squeeze() == labels).sum().item()
    accuracy = correct / len(val_dataset)
    print(f"Epoch {epoch+1}, Val Accuracy: {accuracy:.4f}")
    if accuracy > best_accuracy:
     best_accuracy = accuracy
     counter = 0
     torch.save(model.state_dict(), "breast_cancer_model.pth")
    else:
     counter += 1
    if counter >= patience:
        print("Early Stopping")
        break
print("Model Saved")
loaded_model = MLP()
loaded_model.load_state_dict(
    torch.load("breast_cancer_model.pth", weights_only=True)
)
loaded_model.eval()
print("Model Loaded")
X_train = train_dataset.dataset.X[train_dataset.indices]
y_train = train_dataset.dataset.y[train_dataset.indices]
X_val = val_dataset.dataset.X[val_dataset.indices]
y_val = val_dataset.dataset.y[val_dataset.indices]
lr_model = LogisticRegression()
lr_model.fit(X_train.numpy(), y_train.numpy())
lr_predictions = lr_model.predict(X_val.numpy())
print("Logistic Regression Accuracy:",
      accuracy_score(y_val.numpy(), lr_predictions))
correct = 0
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = loaded_model(inputs)
        predictions = (outputs >= 0.5).float()
        correct += (predictions.squeeze() == labels).sum().item()
loaded_accuracy = correct / len(val_dataset)
print("Loaded Model Accuracy:", loaded_accuracy)
print("Best Model Accuracy:", best_accuracy)