import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import os
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

X, Y = make_circles(n_samples=1000, noise=0.03, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float().unsqueeze(1)
X_test_tensor = torch.from_numpy(X_test).float()
y_test_tensor = torch.from_numpy(y_test).float().unsqueeze(1)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

class CircleModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layer1 = nn.Linear(2, 10)
    self.layer2 = nn.Linear(10, 10)
    self.layer3 = nn.Linear(10, 1)
    self.relu = nn.ReLU()

  def forward(self,x):
    x = self.relu(self.layer1(x))
    x = self.relu(self.layer2(x))
    x = self.layer3(x)
    return x


model=CircleModel()
loss_fn=torch.nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
epochs = 10000

best_test_loss = float('inf')

for epoch in range(epochs):
  model.train()
  for batch_x, batch_y in train_loader:

    optimizer.zero_grad()
    pred = model(batch_x)
    loss = loss_fn(pred, batch_y)
    loss.backward()
    optimizer.step()

  if (epoch + 1) % 10 == 0:
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
      for test_x, test_y in test_loader:
        test_pred = model(test_x)
        test_loss += loss_fn(test_pred, test_y).item()

    avg_test_loss = test_loss / len(test_loader)
    print(f"Epoch {epoch + 1:3d} | Train Loss: {loss.item():10.4f} | Avg Test Loss: {avg_test_loss:10.4f}")


    if avg_test_loss < best_test_loss:
      best_test_loss = avg_test_loss

      torch.save(model.state_dict(), 'best_model.pth')
      print(f"--> New best model saved with Test Loss: {best_test_loss:.4f}")
