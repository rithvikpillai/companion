1. Hyperparameters of the baseline PPO algorithm

Hyperparameter Value Description
Learning rate 0.001 Step size for updates
Clip parameter 0.2 PPO surrogate loss clipping range
Discount factor 0.99 Importance of future rewards
GAE parameter 0.95 Bias-variance tradeoff for advantage
Entropy coefficient 0.01 Encourages exploration
Mini-batch size 4 Number of subsets per epoch
Num learning epochs 5 Number of updates per batch
Desired KL 0.01 Targeted KL divergence for adaptive learning rate
Linear Velocity(x) [-1, 1] Forward linear velocity command (m/s)
Linear Velocity(y) [0, 0] Lateral linear velocity command (m/s)
Angular Velocity(yaw) [-1, 1] Yaw rate command (rad/s)
Friction Range [0.5, 1.25] Ground friction coefficient randomization
Resampling time 10 Interval to sample new commands (s)
Added Mass Range [-1, 1] Payload mass perturbation (kg)
Actor Hidden Dims [512, 256,128] Dimension of the Actor network - LEAVE AS IS FOR NOW
Critic Hidden Dims [512,256,128] Dimension of the Critic network - LEAVE AS IS FOR NOW

2. Hyperparameters of the PD controller

Hyperparameter Value Description
Proportional Gain Kp 80 Stiffness of the virtual spring at each joint
Derivative Gain Kd 5 Damping coefficient to suppress joint oscillations
Action Scale 0.25 Scaling factor for the neural network output
Decimation 4 Number of simulator steps per policy step

Table of noise amplitudes in the observation space. In this study,
different noise levels are applied to distinct raw sensor data.

3. Observation Value Description
Dof pos 0.01 Joint position sensing noise (rad)
Dof vel 1.5 Joint velocity sensing noise (rad/s)
Lin vel 0.1 Base linear velocity noise (m/s)
Ang vel 0.2 Base angular velocity noise (rad/s)
Gravity 0.05 Gravity vector noise (m/s2)