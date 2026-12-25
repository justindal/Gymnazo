# BrickBreaker

A paddle-and-ball game where the agent clears a wall of bricks (Arcade).

## Overview

The ball is served from the middle of the court toward the paddle at a random angle. The agent keeps it in play and breaks 40 bricks, arranged in five rows of eight. Rewards come well after the paddle move that earned them, which makes this a useful step up from ``CartPole``.

Where the ball meets the paddle sets its angle. The center sends it straight up, and the edges send it up to 60 degrees sideways.

## Action Space

Three discrete actions:

| Action | Meaning           |
|--------|-------------------|
| 0      | Move paddle left  |
| 1      | Stay              |
| 2      | Move paddle right |

## Observation Space

A `Box` of 45 values:

| Index | Value                                                             | Range     |
|-------|-------------------------------------------------------------------|-----------|
| 0     | Ball `x`                                                          | 0 to 1    |
| 1     | Ball `y`, growing downward                                        | 0 to 1    |
| 2     | Ball velocity `x`, relative to its speed                          | -1 to 1   |
| 3     | Ball velocity `y`, relative to its speed                          | -1 to 1   |
| 4     | Paddle center                                                     | 0 to 1    |
| 5–44  | One value per brick, row by row from the top, `1` while it stands | 0 or 1    |

## Rewards

- `1` for each broken brick
- `-1` for losing the ball

## Episode Termination

Terminates when the ball is lost or every brick is gone. The registered environment truncates after 2,000 steps.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("BrickBreaker", options: [
    "render_mode": "rgb_array"
])
```

- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Topics

### Environment Types

- ``BrickBreaker``
- ``BrickBreakerValueEnvironment``
- ``BrickBreakerSnapshot``
- ``BrickBreakerView``
