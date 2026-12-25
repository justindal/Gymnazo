# ``Gymnazo``

A reinforcement learning toolkit written in Swift for Apple Platforms.

## Overview

Gymnazo provides a collection of environments and utilities for developing and testing reinforcement learning algorithms. Gymnazo also provides implementations of common reinforcement learning algorithms. Gymnazo is inspired by [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [Stable-baselines3](https://github.com/DLR-RM/stable-baselines3), and closely follows their APIs, for easier development. MLX is also used to benefit Apple Silicon devices. 

## Topics

### Introduction

- <doc:Getting-Started>

### Guides

- <doc:Core-Concepts>
- <doc:Creating-Environments>
- <doc:Reinforcement-Learning>
- <doc:Custom-Networks>
- <doc:Spaces>
- <doc:Typed-Value-Boundary>
- <doc:Wrappers-Gym>
- <doc:Vector-Environments>
- <doc:Rendering-and-Video>
- <doc:Play-and-Benchmarks>

### Environment Catalog

- <doc:Environments>

### Core Protocols

- ``Env``
- ``Space``
- ``TensorSpace``
- ``Wrapper``

### Steps and Results

- ``Step``
- ``Reset``
- ``Info``
- ``InfoValue``
- ``EnvInfoKey``
- ``RenderMode``
- ``RenderOutput``
- ``GymnazoError``

### Space Types

- ``Discrete``
- ``Box``
- ``MultiDiscrete``
- ``MultiBinary``
- ``TextSpace``
- ``Tuple``
- ``Dict``
- ``SequenceSpace``
- ``Graph``
- ``OneOf``
- ``AnySpace``

### Space Utilities

- ``flatten_space(_:)``
- ``flatdim(_:)``
- ``flatten(space:sample:)``
- ``unflatten(space:flattened:)``
- ``batchSpace(_:n:)``
- ``concatenate(space:items:)``
- ``iterate(space:items:)``
- ``createEmptyArray(space:n:)``
- ``packSample(_:space:)``
- ``unpackSample(_:space:)``

### Typed Values

- ``ValueEnvironment``
- ``ValueEnvAdapter``
- ``ValueSpace``
- ``SpaceValue``
- ``AnyValueEnvironment``
- ``AnyValueSpace``
- ``MLXValueCodec``

### Vector Environment Types

- ``VectorEnv``
- ``SyncVectorEnv``
- ``AsyncVectorEnv``
- ``AutoresetMode``
- ``VectorizationMode``
- ``VectorStepResult``
- ``VectorResetResult``
- ``VectorWrapper``
- ``AnyValueVectorEnvironment``
- ``SyncValueVectorEnvironment``
- ``ParallelValueVectorEnvironment``
- ``ValueCollectionSession``
- ``ValueVectorMode``

### Common Wrappers

- ``TimeLimit``
- ``OrderEnforcing``
- ``PassiveEnvChecker``
- ``RecordEpisodeStatistics``
- ``AutoReset``

### Observation Wrappers

- ``TransformObservation``
- ``NormalizeObservation``
- ``FlattenObservation``
- ``FilterObservation``
- ``ReshapeObservation``
- ``ResizeObservation``
- ``RescaleObservation``
- ``GrayscaleObservation``
- ``DtypeObservation``
- ``FrameStackObservation``
- ``MaxAndSkipObservation``
- ``DelayObservation``
- ``TimeAwareObservation``
- ``DiscretizeObservation``

### Action and Reward Wrappers

- ``ClipAction``
- ``RescaleAction``
- ``TransformAction``
- ``DiscretizeAction``
- ``StickyAction``
- ``RepeatAction``
- ``FrameSkip``
- ``TransformReward``
- ``NormalizeReward``
- ``ShapeReward``

### Rendering Wrappers

- ``RenderCollection``
- ``RecordVideo``
- ``HumanRendering``
- ``AddRenderObservation``

### Reinforcement Learning

- ``DQN``
- ``SAC``
- ``PPO``
- ``TD3``
- ``TabularAgent``

### Registration

- ``Gymnazo``
- ``GymnazoRegistry``
- ``EnvSpec``
- ``EnvOptions``
- ``EnvCategory``
- ``EnvCheckError``
- ``ValueEnvSpec``
- ``ValueGymnazoRegistry``
