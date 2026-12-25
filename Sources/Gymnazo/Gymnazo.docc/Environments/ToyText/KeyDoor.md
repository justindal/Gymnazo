# KeyDoor

A grid-world task where the agent must fetch a key before it can reach the goal (ToyText).

## Overview

A wall splits the room in two, with one locked door. The agent starts in the top-left corner, the key is in the bottom-left corner, and the goal is in the bottom-right corner. Walking over the key picks it up, and the door then opens.

The key brings no reward by default, so the agent has to learn that a detour pays off later. The room has no randomness: a seed is accepted but changes nothing.

## Action Space

Four discrete actions:

| Action | Meaning |
|--------|---------|
| 0      | Up      |
| 1      | Right   |
| 2      | Down    |
| 3      | Left    |

Moving into a wall, the locked door or the edge of the room leaves the agent in place.

## Observation Space

One integer: `row * size + column`, plus `size * size` once the agent holds the key. That is 128 states for the default 8-by-8 room and 72 for the 6-by-6 room, so ``TabularAgent`` can use it directly.

## Rewards

- `1` for reaching the goal
- `-0.01` for every other step
- `key_reward` is added when the key is picked up (default `0`)

The small step cost encourages a new agent to try moves it has not made yet, and favors shorter routes.

## Episode Termination

Terminates when the agent reaches the goal. The registered environment truncates after 200 steps. The shortest route takes 20 steps in the 8-by-8 room and 14 in the 6-by-6 room.

## Arguments

```swift
import Gymnazo

let env = try await Gymnazo.make("KeyDoor", options: [
    "size": 6,
    "key_reward": 0.1
])
```

- `size` (Int, optional): Cells along each side, `6` or `8`. Default `8`.
- `key_reward` (Double, optional): Extra reward for picking up the key. Default `0`.
- `render_mode` (String, optional): `"ansi"`, `"human"`, or `"rgb_array"`.

## Topics

### Environment Types

- ``KeyDoor``
- ``KeyDoorValueEnvironment``
- ``KeyDoorSnapshot``
- ``KeyDoorCell``
- ``KeyDoorView``
