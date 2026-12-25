# 2048

Slide and merge numbered tiles to build the largest tile you can (Arcade).

## Overview

The board is a 4 × 4 grid. Each move slides every tile as far as it can go in one direction, and two equal tiles that meet merge into their sum. After a move that changes the board, a new tile appears on a random empty cell: a 2, or a 4 one time in ten. The registered id is `"2048"`, and the type is ``TwentyFortyEight``.

## Action Space

Four discrete actions:

| Action | Meaning |
|--------|---------|
| 0      | Up    |
| 1      | Right |
| 2      | Down  |
| 3      | Left  |

A move that changes nothing is accepted. It earns no reward and adds no tile, and `action_mask` marks it as not allowed.

## Observation Space

A `Box` of shape `[16]` with values in `[0, 1]`, one per cell, row by row. An empty cell is `0`, and a tile of value `v` is `log2(v) / 16`.

## Rewards

- The sum of the tiles created by merges in the move
- `-1` more when the move leaves no possible move

## Episode Termination

Terminates when no move can change the board. The registered environment truncates after 10,000 steps. `info` holds `score`, `max_tile`, `game_over` and `action_mask`, which says for each action whether it would change the board.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("2048", options: [
    "render_mode": "rgb_array"
])
```

- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Topics

### Environment Types

- ``TwentyFortyEight``
- ``TwentyFortyEightValueEnvironment``
- ``TwentyFortyEightSnapshot``
- ``TwentyFortyEightView``
