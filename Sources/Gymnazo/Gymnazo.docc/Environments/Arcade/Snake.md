# Snake

Grow a snake by eating food without hitting the walls or its own body (Arcade).

## Overview

The snake moves one cell per step on a 12 × 12 board. Eating food makes it one cell longer, and new food appears on a free cell. Food placement follows the reset seed.

## Action Space

Three discrete actions, relative to the snake's heading:

| Action | Meaning |
|--------|---------|
| 0      | Go straight |
| 1      | Turn right  |
| 2      | Turn left   |

## Observation Space

A `Box` of shape `[148]` with values in `[0, 1]`. The first 144 values are the board, row by row: `0` for empty, `1/3` for the body, `2/3` for the head and `1` for food. The last four values are a one-hot encoding of the heading.

## Rewards

- `1` for eating food
- `-0.01` for any other move
- `-1` for a collision

## Episode Termination

Terminates on a collision, or with a win when the snake fills the board. The registered environment truncates after 1,000 steps. `info["score"]` holds the food eaten and `info["won"]` whether the board was filled.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("Snake", options: [
    "render_mode": "rgb_array"
])
```

- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Topics

### Environment Types

- ``Snake``
- ``SnakeValueEnvironment``
- ``SnakeSnapshot``
- ``SnakeCell``
- ``SnakeView``
