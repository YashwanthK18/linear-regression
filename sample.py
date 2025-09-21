import numpy as np
import matplotlib.pyplot as plt

# Generate random data
np.random.seed(42)
x = np.random.randint(30, 70, 50)
y = np.random.randint(30, 70, 50)

# Gradient descent function
def lr(x, y, m, b, l):
    m_grad = 0
    b_grad = 0
    n = len(x)
    for i in range(n):
        y_pred = m * x[i] + b
        m_grad += -2 * x[i] * (y[i] - y_pred)
        b_grad += -2 * (y[i] - y_pred)
    m -= l * (m_grad / n)
    b -= l * (b_grad / n)
    return m, b

# Train
m, b = 0, 0
learning_rate = 0.0001
for i in range(1000):
    m, b = lr(x, y, m, b, learning_rate)

print("Final slope (m):", m)
print("Final intercept (b):", b)

# Plot data
plt.scatter(x, y, label="Data points")
x_line = np.linspace(30, 70, 100)
y_line = m * x_line + b
plt.plot(x_line, y_line, color="red", label="Regression line")

plt.legend()
plt.show()
