# FlappyBird

Fly through gaps in a stream of pipes by choosing when to flap (Arcade).

## Overview

The bird stays at a fixed horizontal position while pipes scroll toward it. Gravity pulls the bird down, and each flap sets its upward velocity. The episode ends when the bird hits a pipe, the ground or the top of the screen.

## Action Space

Two discrete actions:

| Action | Meaning |
|--------|---------|
| 0      | Coast   |
| 1      | Flap    |

## Observation Space

A `Box` of shape `[4]` with values in `[-1, 1]`:

| Index | Meaning |
|-------|---------|
| 0     | Bird height |
| 1     | Bird vertical velocity |
| 2     | Horizontal distance to the next pipe |
| 3     | Height of the next gap's center |

## Rewards

- `0.1` for each step survived
- `1` more for each pipe passed
- `-1` for a collision

## Episode Termination

Terminates on a collision. The registered environment truncates after 10,000 steps. `info["score"]` holds the number of pipes passed.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("FlappyBird", options: [
    "render_mode": "rgb_array"
])
```

- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Topics

### Environment Types

- ``FlappyBird``
- ``FlappyBirdValueEnvironment``
- ``FlappyBirdSnapshot``
- ``FlappyBirdPipeSnapshot``
- ``FlappyBirdView``
