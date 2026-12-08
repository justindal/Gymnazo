# Environments

Gymnazo includes a growing set of Gymnasium-style environments.

## Overview

Create any of them by id with ``Gymnazo/make(_:renderMode:maxEpisodeSteps:autoreset:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:options:)-(String,_,_,_,_,_,_,_,_,_)``, or call ``Gymnazo/printRegistry(columns:excludeGroups:registry:)`` to list every registered id.

## Topics

### Classic Control

- <doc:CartPole>
- <doc:MountainCar>
- <doc:MountainCarContinuous>
- <doc:Acrobot>
- <doc:Pendulum>

### Box2D

- <doc:LunarLander>
- <doc:LunarLanderContinuous>
- <doc:CarRacing>

### ToyText

- <doc:FrozenLake>
- <doc:Taxi>
- <doc:CliffWalking>
- <doc:Blackjack>

### Arcade

- <doc:FlappyBird>
- <doc:Snake>
- <doc:TwentyFortyEight>
- <doc:MetroRunner>

### Environment Types

- ``CartPole``
- ``MountainCar``
- ``MountainCarContinuous``
- ``Acrobot``
- ``Pendulum``
- ``FrozenLake``
- ``LunarLander``
- ``LunarLanderContinuous``
- ``CarRacing``
- ``CarRacingDiscrete``
- ``Taxi``
- ``CliffWalking``
- ``Blackjack``
- ``FlappyBird``
- ``Snake``
- ``TwentyFortyEight``
- ``MetroRunner``
- ``MetroRunnerValueEnvironment``
