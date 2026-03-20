import numpy as np
import matplotlib.pyplot as plt

class ExtendedKalmanFilter:
    def __init__(self, initial_state, initial_covariance, process_noise, measurement_noise):
        """
        Initialize EKF.
        
        Args:
            initial_state: [x, y, x_dot, y_dot]
            initial_covariance: Initial state covariance (4x4)
            process_noise: Process noise covariance (4x4)
            measurement_noise: Measurement noise covariance (2x2)
        """
        self.state = initial_state
        self.covariance = initial_covariance
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def predict(self, dt):
        """
        Predict step (nonlinear motion model).
        Assumes coordinated turn model with known turn rate.
        """
        x, y, x_dot, y_dot = self.state
        
        # Nonlinear state transition (constant velocity + turn)
        turn_rate = 0.1  # Rad/s (example)
        new_x = x + (np.sin(turn_rate * dt) / turn_rate) * x_dot - ((1 - np.cos(turn_rate * dt)) / turn_rate) * y_dot
        new_y = y + ((1 - np.cos(turn_rate * dt)) / turn_rate) * x_dot + (np.sin(turn_rate * dt) / turn_rate) * y_dot
        new_x_dot = x_dot * np.cos(turn_rate * dt) - y_dot * np.sin(turn_rate * dt)
        new_y_dot = x_dot * np.sin(turn_rate * dt) + y_dot * np.cos(turn_rate * dt)
        
        self.state = np.array([new_x, new_y, new_x_dot, new_y_dot])
        
        # Jacobian of motion model (F)
        F = np.array([
            [1, 0, np.sin(turn_rate*dt)/turn_rate, -(1-np.cos(turn_rate*dt))/turn_rate],
            [0, 1, (1-np.cos(turn_rate*dt))/turn_rate, np.sin(turn_rate*dt)/turn_rate],
            [0, 0, np.cos(turn_rate*dt), -np.sin(turn_rate*dt)],
            [0, 0, np.sin(turn_rate*dt), np.cos(turn_rate*dt)]
        ])
        
        # Update covariance
        self.covariance = F @ self.covariance @ F.T + self.process_noise

    def update(self, measurement):
        """
        Update step (nonlinear measurement model).
        Measurement: [range, bearing]
        """
        x, y, _, _ = self.state
        
        # Predicted measurement (h(x))
        predicted_range = np.sqrt(x**2 + y**2)
        predicted_bearing = np.arctan2(y, x)
        predicted_measurement = np.array([predicted_range, predicted_bearing])
        
        # Jacobian of measurement model (H)
        H = np.array([
            [x/predicted_range, y/predicted_range, 0, 0],
            [-y/(x**2 + y**2), x/(x**2 + y**2), 0, 0]
        ])
        
        # Kalman gain
        S = H @ self.covariance @ H.T + self.measurement_noise
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        # Update state and covariance
        self.state += K @ (measurement - predicted_measurement)
        self.covariance = (np.eye(4) - K @ H) @ self.covariance

# --- Simulation ---
np.random.seed(42)

# True trajectory (circular motion)
dt = 0.1
steps = 100
true_states = []
for t in np.arange(0, steps*dt, dt):
    true_states.append([np.cos(0.1*t), np.sin(0.1*t), -0.1*np.sin(0.1*t), 0.1*np.cos(0.1*t)])

# Noisy measurements (range/bearing)
measurements = []
for state in true_states:
    x, y, _, _ = state
    noise = np.random.multivariate_normal([0, 0], np.diag([0.1, 0.01]))
    measurements.append([
        np.sqrt(x**2 + y**2) + noise[0],  # Range + noise
        np.arctan2(y, x) + noise[1]       # Bearing + noise
    ])

# Initialize EKF
initial_state = np.array([1, 0, 0, 0.1])  # Start at (1, 0) with velocity (0, 0.1)
initial_covariance = np.diag([0.1, 0.1, 0.1, 0.1])
process_noise = np.diag([0.01, 0.01, 0.01, 0.01])
measurement_noise = np.diag([0.1, 0.01])

ekf = ExtendedKalmanFilter(initial_state, initial_covariance, process_noise, measurement_noise)

# Run EKF
estimated_states = []
for z in measurements:
    ekf.predict(dt)
    ekf.update(z)
    estimated_states.append(ekf.state.copy())

# Plot results
true_states = np.array(true_states)
estimated_states = np.array(estimated_states)
measurements_xy = np.array([ [r*np.cos(theta), r*np.sin(theta)] for r, theta in measurements ])

plt.figure(figsize=(10, 6))
plt.plot(true_states[:, 0], true_states[:, 1], 'g-', label="True trajectory")
plt.plot(measurements_xy[:, 0], measurements_xy[:, 1], 'rx', label="Noisy measurements")
plt.plot(estimated_states[:, 0], estimated_states[:, 1], 'b--', label="EKF estimate")
plt.legend()
plt.xlabel("X")
plt.ylabel("Y")
plt.title("EKF for Nonlinear Object Tracking")
plt.grid(True)
plt.show()