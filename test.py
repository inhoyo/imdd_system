import matplotlib.pyplot as plt
import numpy as np

# Create data points
x = np.linspace(0, 10, 100)
y = np.sin(x)

# Create the plot
plt.figure(figsize=(8, 4))
plt.plot(x, y, label="Sin(x)", color="royalblue", linewidth=2)

# Add labels and formatting
plt.title("Python Environment Check: Success!", fontsize=14)
plt.xlabel("X Axis")
plt.ylabel("Y Axis")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

# Display the plot
plt.show()