# Drone

A drone with two rotors, seen from the side, that must fly to a target and hold there (Classic Control).

## Overview

The drone starts at a random spot in a 4-by-4 m arena, almost level, with a target somewhere else in the arena. Both rotors push along the drone's own up axis. To move sideways the agent has to tilt, and then level out again before it overshoots. The two controls only work well together, which makes this a good next step after ``Pendulum`` for ``SAC``, ``TD3`` or ``PPO``.

## Action Space

A `Box` of two values from -1 to 1:

| Index | Value               |
|-------|---------------------|
| 0     | Left rotor command  |
| 1     | Right rotor command |

`0` on both rotors balances gravity exactly. `1` gives 60% more thrust than that and `-1` gives 60% less. Commands outside the range are clipped.

## Observation Space

A `Box` of nine values, each scaled to the range -1 to 1:

| Index | Value                           | Unscaled range |
|-------|---------------------------------|----------------|
| 0, 1  | Position (`x`, `y`)             | ±2 m           |
| 2, 3  | Velocity (`x`, `y`), clipped    | ±5 m/s         |
| 4, 5  | Sine and cosine of the tilt     | ±1             |
| 6     | Angular velocity, clipped       | ±10 rad/s      |
| 7, 8  | Offset to the target (`x`, `y`) | ±4 m           |

## Rewards

Each step gives up to `1` at the target, falling to `0` two meters away. Two small costs are taken off: up to `0.1` for tilting and up to `0.05` for thrust away from hover.

Crashing gives `-10` instead.

## Episode Termination

Terminates when the drone crashes, which means it leaves the arena or tilts past 90 degrees. The registered environment truncates after 250 steps, or 10 seconds of flight.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("Drone", options: [
    "enable_wind": true,
    "moving_target": true
])
```

- `enable_wind` (Bool, optional): Adds sideways gusts. Default `false`.
- `wind_power` (Double, optional): The strongest gust, in m/s². Default `1`.
- `moving_target` (Bool, optional): Moves the target in a circle. Default `false`.
- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Topics

### Environment Types

- ``Drone``
- ``DroneValueEnvironment``
- ``DroneSnapshot``
- ``DroneView``
