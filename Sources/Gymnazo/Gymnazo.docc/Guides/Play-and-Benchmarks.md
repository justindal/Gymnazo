# Playing and Benchmarking Environments

Play an environment with the keyboard and measure how fast it steps, resets and renders.

## Playing with the keyboard

Gymnasium's `play` opens a pygame window. In Gymnazo, ``PlaySession`` holds the play loop and ``PlayView`` shows it in SwiftUI with keyboard input:

```swift
import Gymnazo
import MLX
import SwiftUI

@main
struct PlayCartPole: App {
    @State private var session = try! PlaySession(
        env: CartPole(renderMode: .rgbArray),
        keysToAction: [
            ["a"]: MLXArray(Int32(0)),
            ["d"]: MLXArray(Int32(1)),
        ],
        noop: MLXArray(Int32(0)),
        seed: 0
    )

    var body: some Scene {
        WindowGroup {
            PlayView(session: session, zoom: 1.5)
        }
    }
}
```

`keysToAction` maps sets of keys held together to an action; held keys with no entry take `noop`. Use `KeyEquivalent.leftArrow.character` and similar for special keys. `waitOnPlayer: true` pauses the environment until a key is held, and `fps` defaults to the environment's `renderFPS`.

The session's `callback` receives a ``PlayTransition`` after every step, with the same values as Gymnasium's play callback.

## Plotting while playing

``PlayPlot`` keeps the last `horizon` values computed from each step, like Gymnasium's `PlayPlot`, and ``PlayPlotView`` charts them:

<!-- example
import SwiftUI
let keys: [Set<Character>: MLXArray] = [["a"]: MLXArray(Int32(0))]
-->
```swift
let plot = PlayPlot(horizon: 200, names: ["reward"]) { [$0.reward] }
let session = try PlaySession(
    env: CartPole(renderMode: .rgbArray),
    keysToAction: keys,
    noop: MLXArray(Int32(0)),
    callback: plot.record
)

HStack {
    PlayView(session: session)
    PlayPlotView(plot: plot)
}
```

## Benchmarks

The helpers from Gymnasium's `gymnasium.utils.performance` run for `targetDuration` (5 seconds by default) and return operations per second:

```swift
var env = CartPole()
let stepsPerSecond = try benchmarkStep(env: &env, seed: 0)
let initsPerSecond = try benchmarkInit(seed: 0) { CartPole() }

var rendered = CartPole(renderMode: .rgbArray)
_ = try rendered.reset(seed: 0)
let rendersPerSecond = try benchmarkRender(env: rendered)
```

``benchmarkStep(env:targetDuration:seed:)`` samples random actions and resets when an episode ends. Each observation is evaluated, so lazy MLX work is part of the measurement.

## Topics

- ``PlaySession``
- ``PlayView``
- ``PlayTransition``
- ``PlayPlot``
- ``PlayPlotView``
- ``benchmarkStep(env:targetDuration:seed:)``
- ``benchmarkInit(targetDuration:seed:makeEnv:)``
- ``benchmarkRender(env:targetDuration:)``
