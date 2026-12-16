
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# 2. Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# 3. Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 4. Create Dataset class
class CsvDataset(Dataset):

    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)

# 5. Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)


# 6. Build MLP model
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

print("Total Parameters:",
      sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 7. Training loop with early stopping
best_accuracy = 0
patience = 5
counter = 0

for epoch in range(40):

    model.train()
    total_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()
    predictions = []
    actual = []

    with torch.no_grad():
        for features, labels in val_loader:
            outputs = model(features)
            predictions.extend(outputs.argmax(1).tolist())
            actual.extend(labels.tolist())

    accuracy = accuracy_score(actual, predictions)

    print(
        f"Epoch {epoch+1}/40 | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Accuracy: {accuracy:.4f}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        counter = 0
        torch.save(model.state_dict(), "Task2_PyTorch/best_model.pth")
    else:
        counter += 1

    if counter >= patience:
        print("Early Stopping Applied")
        break


# 8. Load saved model
new_model = MLP()
new_model.load_state_dict(
    torch.load("Task2_PyTorch/best_model.pth",
               map_location="cpu", weights_only=True)
)
new_model.eval()

# 9. Check reloaded model accuracy
predictions = []

with torch.no_grad():
    for features, labels in val_loader:
        outputs = new_model(features)
        predictions.extend(outputs.argmax(1).tolist())

reload_accuracy = accuracy_score(y_val, predictions)

print("Best Validation Accuracy:", round(best_accuracy, 4))
print("Reloaded Model Accuracy:", round(reload_accuracy, 4))


# 10. Compare with Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_val)
lr_accuracy = accuracy_score(y_val, lr_predictions)

print("Logistic Regression Accuracy:",
      round(lr_accuracy, 4))
