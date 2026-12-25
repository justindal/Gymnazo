# Falling Blocks

Place falling pieces so that they fill and clear whole lines (Arcade).

## Overview

Each piece covers four cells in one of seven shapes. The agent picks a turn and a column, the piece drops straight down, and the next one appears. A full line disappears, and the lines above it move down. The pieces are drawn at random from the reset seed. The registered id is `"FallingBlocks"`, and the type is ``FallingBlocks``.

The board starts small, 6 columns by 12 rows, so an agent sees many lines in a short run. The full-size board has 10 columns and 20 rows.

## Action Space

One discrete action places a whole piece: `turn * width + column`. That is 24 actions on the default board.

- `turn` is the number of quarter turns clockwise, from `0` to `3`.
- `column` is where the left edge of the turned piece goes, counted from `0`.

`action_mask` allows the actions that place the piece. It leaves out columns where the piece doesn't fit, and turns that repeat a shape: the square looks the same after every turn, and the bar after two. An action that isn't allowed changes nothing and earns no reward.

## Observation Space

A `Box` with values in `[0, 1]`. On the default board it has shape `[26]`:

| Index | Value |
|-------|-------|
| 0–5   | Height of each column, divided by the board's height |
| 6–11  | Empty cells below the top of each column, divided by the board's height |
| 12–18 | The piece to place, one-hot |
| 19–25 | The piece after it, one-hot |

The one-hot values follow the order of ``FallingBlocksPiece``. With `observes_board`, the heights and holes make way for the whole board, row by row from the top, with `1` for a filled cell. The shape is then `[86]`. The board is part of a flat list, so reading it with convolutions takes a network of your own, as in <doc:Custom-Networks>.

## Rewards

- `1`, `3`, `5` or `8` for clearing one, two, three or four lines with one piece
- `-1` when the next piece fits nowhere

## Episode Termination

Terminates when the next piece fits nowhere. The registered environment truncates after 1,000 steps. `info` holds `score` (the total reward for lines), `lines`, `game_over` and `action_mask`.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("FallingBlocks", options: [
    "width": 10,
    "height": 20
])
```

- `width` (Int, optional): Columns, from `4` to `20`. Default `6`.
- `height` (Int, optional): Rows, from `4` to `40`. Default `12`.
- `observes_board` (Bool, optional): Observe every cell instead of heights and holes. Default `false`.
- `render_mode` (String, optional): `"human"` or `"rgb_array"`.

## Playing with the Keyboard

With these keys, `1` to `6` drop the piece in a column. Holding `q`, `w` or `e` as well turns it once, twice or three times:

```swift
var keys: [Set<Character>: MLXArray] = [:]
for (turn, held) in ["", "q", "w", "e"].enumerated() {
    for column in 0..<6 {
        keys[Set("\(column + 1)\(held)")] = MLXArray(Int32(turn * 6 + column))
    }
}
let session = try PlaySession(
    env: FallingBlocks(renderMode: .rgbArray),
    keysToAction: keys,
    noop: MLXArray(Int32(5)),
    waitOnPlayer: true
)
```

Action `5` works as the action that does nothing, because no piece fits in the last column before it turns. See <doc:Play-and-Benchmarks> for the view that shows the session.

## Topics

### Environment Types

- ``FallingBlocks``
- ``FallingBlocksValueEnvironment``
- ``FallingBlocksSnapshot``
- ``FallingBlocksPiece``
- ``FallingBlocksView``
