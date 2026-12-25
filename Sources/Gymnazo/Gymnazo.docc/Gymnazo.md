# ``Gymnazo``

A reinforcement learning toolkit written in Swift for Apple Platforms.

## Overview

Gymnazo provides a collection of environments and utilities for developing and testing reinforcement learning algorithms. Gymnazo also provides implementations of common reinforcement learning algorithms. Gymnazo is inspired by [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [Stable-baselines3](https://github.com/DLR-RM/stable-baselines3), and closely follows their APIs, for easier development. MLX is also used to benefit Apple Silicon devices. 

## Topics

### Get started

- <doc:Getting-Started>
- <doc:Core-Concepts>
- <doc:Environments>

### Use an environment

- ``Gymnazo``
- ``Env``
- ``Step``
- ``Reset``
- ``Info``
- ``InfoValue``
- ``EnvInfoKey``
- ``SeededGenerator``
- ``GymnazoError``

### Describe observations and actions

- <doc:Spaces>
- ``Space``
- ``Box``
- ``Discrete``
- ``MultiDiscrete``
- ``MultiBinary``
- ``Dict``
- ``Tuple``

### Write your own environment

- <doc:Creating-Environments>
- <doc:Typed-Value-Boundary>
- ``ValueEnvironment``
- ``ValueEnvAdapter``
- ``TensorValue``
- ``ValueStep``
- ``ValueReset``

### Change an environment with wrappers

- <doc:Wrappers-Gym>
- ``Wrapper``
- ``ObservationWrapper``
- ``ActionWrapper``
- ``RewardWrapper``

### Run many environments at once

- <doc:Vector-Environments>
- ``VectorEnv``
- ``SyncVectorEnv``
- ``AsyncVectorEnv``
- ``ParallelValueVectorEnvironment``

### Train an agent

- <doc:Reinforcement-Learning>
- ``DQN``
- ``PPO``
- ``SAC``
- ``TD3``
- ``TabularAgent``

### Follow and stop training

- ``LearnCallbacks``
- ``MetricKey``
- ``Callback``
- ``EvalCallback``
- ``CheckpointCallback``
- ``Logger``

### Use your own network

- <doc:Custom-Networks>
- ``FeaturesExtractor``
- ``FeaturesExtractorRegistry``

### Draw, record and play

- <doc:Rendering-and-Video>
- <doc:Play-and-Benchmarks>
- ``RenderMode``
- ``RenderOutput``
- ``RecordVideo``
- ``HumanRendering``
- ``PlayView``
