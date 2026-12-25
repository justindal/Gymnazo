# Minesweeper

Open every cell of a board that hides no mine (Arcade).

## Overview

The board hides some mines. Opening a cell shows how many of its up to eight neighbors are mines, and a cell that touches no mine opens its neighbors too. The first cell opened is never a mine. The registered id is `"Minesweeper"`, and the type is ``Minesweeper``.

The default board has 5 × 5 cells and 3 mines, small enough to learn on in a short run. The classic beginner board has 9 × 9 cells and 10 mines.

## Action Space

One discrete action per cell, which opens it. The cell in row `r` and column `c`, both counted from 0 at the top left, is action `r * width + c`. The default board has 25 actions.

Opening an open cell is accepted, but it changes nothing and earns no reward. `action_mask` marks it as not allowed, so an agent that follows masks never repeats a cell.

## Observation Space

A `Box` of shape `[height * width * 2]` with values in `[0, 1]`. Each cell has two values, row by row:

- `1` when the cell is open, otherwise `0`
- the number of mines around it divided by 8, or `0` while it is closed

Reshaped to `[height, width, 2]`, it is an image with two channels.

## Rewards

- Each step earns the share of the board's safe cells that it opened, so opening all of them adds up to `1`
- `1` more for opening the last safe cell
- `-1` for opening a mine

A won game returns `2`.

## Episode Termination

Terminates when every safe cell is open or a mine is opened. The registered environment truncates after 1,000 steps, which is more than any board has cells. `info` holds `safe_cells_left`, `won` and `action_mask`, which allows the closed cells until the game is over.

The same seed and the same first action always give the same mines.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("Minesweeper", options: [
    "width": 9,
    "height": 9,
    "mines": 10
])
```

- `width` (Int, optional): Number of columns, from 2 to 30. Default `5`.
- `height` (Int, optional): Number of rows, from 2 to 30. Default `5`.
- `mines` (Int, optional): Number of mines. At least one cell has to be safe. Default `3`.
- `render_mode` (String, optional): `"ansi"`, `"human"`, or `"rgb_array"`.

## Playing with the keyboard

A board with 5 columns and 4 rows fits the left side of a QWERTY keyboard, one key per cell:

```swift
import Gymnazo
import MLX

let keys = Array("12345qwertasdfgzxcvb").enumerated().map { cell, key in
    (Set([key]), MLXArray(Int32(cell)))
}
let session = try PlaySession(
    env: Minesweeper(renderMode: .rgbArray, height: 4),
    keysToAction: Dictionary(uniqueKeysWithValues: keys),
    noop: MLXArray(Int32(0)),
    waitOnPlayer: true
)
```

`waitOnPlayer` keeps the game still until a key is pressed. Show the session in a ``PlayView``.

## Topics

### Environment Types

- ``Minesweeper``
- ``MinesweeperValueEnvironment``
- ``MinesweeperSnapshot``
- ``MinesweeperCell``
- ``MinesweeperView``
