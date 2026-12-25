# Environments

Gymnazo includes a growing set of Gymnasium-style environments.

## Overview

Create any of them by id with ``Gymnazo/make(_:renderMode:maxEpisodeSteps:autoreset:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:options:)-(String,_,_,_,_,_,_,_,_,_)``, or call ``Gymnazo/printRegistry(columns:excludeGroups:registry:)`` to list every registered id.

## Topics

### Classic Control

- <doc:CartPole-Environment>
- <doc:MountainCar-Environment>
- <doc:MountainCarContinuous-Environment>
- <doc:Acrobot-Environment>
- <doc:Pendulum-Environment>
- <doc:Drone-Environment>

### Box2D

- <doc:LunarLander-Environment>
- <doc:LunarLanderContinuous-Environment>
- <doc:CarRacing-Environment>

### ToyText

- <doc:FrozenLake-Environment>
- <doc:Taxi-Environment>
- <doc:CliffWalking-Environment>
- <doc:KeyDoor-Environment>
- <doc:Blackjack-Environment>

### Arcade

- <doc:BrickBreaker-Environment>
- <doc:FlappyBird-Environment>
- <doc:Snake-Environment>
- <doc:Minesweeper-Environment>
- <doc:TwentyFortyEight-Environment>
- <doc:FallingBlocks-Environment>
- <doc:MetroRunner-Environment>

### Environment Types

- ``CartPole``
- ``MountainCar``
- ``MountainCarContinuous``
- ``Acrobot``
- ``Pendulum``
- ``Drone``
- ``DroneValueEnvironment``
- ``FrozenLake``
- ``LunarLander``
- ``LunarLanderContinuous``
- ``CarRacing``
- ``CarRacingDiscrete``
- ``Taxi``
- ``CliffWalking``
- ``KeyDoor``
- ``KeyDoorValueEnvironment``
- ``Blackjack``
- ``BrickBreaker``
- ``BrickBreakerValueEnvironment``
- ``FlappyBird``
- ``Snake``
- ``Minesweeper``
- ``TwentyFortyEight``
- ``FallingBlocks``
- ``MetroRunner``
- ``MetroRunnerValueEnvironment``
