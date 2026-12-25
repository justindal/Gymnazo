# Acrobot

A two-link pendulum with only the second joint actuated (Classic Control).

## Overview

Swing the free end of a two-link chain above a target height by applying discrete torques at the actuated joint.

## Action Space

Three discrete actions:

| Action | Meaning |
|--------|---------|
| 0      | Apply -1 torque |
| 1      | Apply 0 torque  |
| 2      | Apply +1 torque |

## Observation Space

An `MLXArray` of shape `(6,)`:

| Index | Observation |
|------:|-------------|
| 0     | `cos(theta1)` |
| 1     | `sin(theta1)` |
| 2     | `cos(theta2)` |
| 3     | `sin(theta2)` |
| 4     | `dtheta1` |
| 5     | `dtheta2` |

## Rewards

`-1` each step until termination; `0` on the termination step.

## Episode Termination

Terminates when:

- \(-\cos(\theta_1) - \cos(\theta_2 + \theta_1) > 1.0\)

Truncation is typically handled by the default `maxEpisodeSteps` wrapper for the registered env.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("Acrobot", options: [
    "render_mode": "human",
    "torque_noise_max": 0.0
])
```

- `render_mode` (String, optional): `"human"` or `"rgb_array"`.
- `torque_noise_max` (Float, default 0.0): uniform noise added to the applied torque.

Reset supports optional bounds, as in Gymnasium:

```swift
var env = try await Gymnazo.make("Acrobot")
let reset = try env.reset(seed: 0, options: ["low": -0.02, "high": 0.02])
```

- `options["low"]` (number, default -0.1): lower bound for both link angles and angular velocities, sampled uniformly.
- `options["high"]` (number, default 0.1): upper bound for both link angles and angular velocities, sampled uniformly.

Numbers may be `Double`, `Float` or `Int`. Non-numeric values, non-finite values or `low > high` throw ``GymnazoError/invalidConfiguration(_:)``.

Note: `"rgb_array"` is currently not implemented for this environment and returns `nil`.

## Topics

### Environment Types

- ``Acrobot``
- ``AcrobotValueEnvironment``
- ``AcrobotSnapshot``
- ``AcrobotView``
