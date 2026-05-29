# Make predictions on the test set
with torch.no_grad():
  test_predictions = loaded_model(X_test_tensor)

# Convert predictions and actual values to numpy for plotting
predictions_np = test_predictions.squeeze().numpy()
actual_np = y_test_tensor.squeeze().numpy()

# Plotting
plt.figure(figsize=(10, 6))
plt.scatter(X_test[:, 0], X_test[:, 1], c=actual_np, cmap='viridis', label='Actual', alpha=0.7)
plt.title('Actual vs. Predicted for Test Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.colorbar(label='Actual Class')
plt.grid(True)
plt.show()
x_min, x_max = X_test[:, 0].min() - 0.1, X_test[:, 0].max() + 0.1
y_min, y_max = X_test[:, 1].min() - 0.1, X_test[:, 1].max() + 0.1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))

mesh_tensor = torch.from_numpy(np.c_[xx.ravel(), yy.ravel()]).float()
with torch.no_grad():
    Z = loaded_model(mesh_tensor).squeeze().numpy()

Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 6))
plt.contourf(xx, yy, Z, levels=np.linspace(Z.min(), Z.max(), 10), cmap='viridis', alpha=0.5)
plt.colorbar(label='Predicted Value')
plt.scatter(X_test[:, 0], X_test[:, 1], c=actual_np, cmap='viridis', edgecolors='k', label='Actual Points')
plt.title('Model Decision Boundary on Test Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()
