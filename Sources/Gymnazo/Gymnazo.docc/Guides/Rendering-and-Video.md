# Rendering and Video

Capture frames from any bundled environment, show them live, record MP4 or GIF videos, and train on pixels.

## Overview

Every bundled environment supports the `rgb_array` render mode. With it, ``Env/render()`` returns a `CGImage` drawn with CoreGraphics. Rendering is nonisolated, so it works off the main actor, inside vector environments, and in tests.

```swift
import Gymnazo

var env = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array"])
_ = try env.reset(seed: 0)
let frame = try env.render()?.image      // CGImage, 600 × 400
let pixels = frame?.toMLXArray()         // [400, 600, 3] uint8
```

`render_mode` accepts a ``RenderMode`` or Gymnasium's string (`"human"`, `"rgb_array"`, `"ansi"`).

Frame sizes follow Gymnasium where the environment exists there: 600 × 400 for CartPole, MountainCar and LunarLander, and 500 × 500 for Acrobot and Pendulum. Toy text frames have sizes of their own, which differ from Gymnasium's sprite renders.

The SwiftUI views, such as ``CartPoleView``, are for people to watch and have their own drawings. They look different from the `rgb_array` frames, which stay plain so that recordings and pixel observations don't change when a view does. ``CarRacingView`` is the exception: it shares its drawing with the frames.

## Recording Video

``RecordVideo`` mirrors `gymnasium.wrappers.RecordVideo`. It needs an `rgb_array` environment and writes H.264 MP4 through AVFoundation or animated GIF through ImageIO.

```swift
let folder = URL.documentsDirectory.appending(path: "videos")
var env = try CartPole(renderMode: .rgbArray)
    .recordingVideo(to: folder, episodeTrigger: { $0 % 10 == 0 }, format: .mp4)

for episode in 0..<50 {
    _ = try env.reset(seed: UInt64(episode))
    // step until the episode ends…
}
env.close()   // finishes any open recording
print(env.recordedFiles)
```

- **Triggers:** `episodeTrigger` starts a recording at the start of chosen episodes. `stepTrigger` starts one at chosen global steps. With neither trigger, episodes follow ``cappedCubicVideoSchedule(_:)``: 0, 1, 8, 27, …, 729, then every 1000th.
- **Length:** `videoLength: 0` records whole episodes. A positive value records exactly that many frames.
- **Names:** files are named `{namePrefix}-episode-{n}` or `{namePrefix}-step-{n}`.
- **Frame rate:** `fps` defaults to the registered spec's `renderFPS` (set by `Gymnazo.make`), or 30.

Call `close()` before reading the last file: it finishes any recording still open.

To write frames you already collected, use ``saveVideo(frames:videoFolder:fps:format:episodeTrigger:stepTrigger:videoLength:namePrefix:episodeIndex:stepStartingIndex:)``, which mirrors `gymnasium.utils.save_video.save_video`.

## Showing Frames Live

``HumanRendering`` turns an `rgb_array` environment into a `human` one. It publishes each frame to a ``FrameStream``, and ``FrameStreamView`` displays that stream in SwiftUI. This is Gymnazo's counterpart to Gymnasium's pygame window.

<!-- example
import SwiftUI
-->
```swift
let stream = FrameStream()
var env = try CartPole(renderMode: .rgbArray).humanRendered(stream: stream)

// In SwiftUI:
FrameStreamView(stream: stream)

// Or consume frames directly:
for await frame in stream.frames() {
    print(frame)
}
```

## Watching in 3D

The separate `GymnazoRealityKit` library has live 3D views of two environments, drawn with RealityKit:

- `MetroRunner3DView` follows the runner from behind.
- `CarRacing3DView` follows the car from behind.

Add the library to your target beside `Gymnazo`:

<!-- example: skip -->
```swift
.product(name: "GymnazoRealityKit", package: "Gymnazo")
```

Each view shows one snapshot. Give it a new one after every step:

```swift
import Gymnazo
import GymnazoRealityKit
import SwiftUI

struct RunView: View {
    let snapshot: MetroRunnerSnapshot   // from MetroRunner.currentSnapshot

    var body: some View {
        MetroRunner3DView(snapshot: snapshot)
    }
}
```

The views are for people to watch. Frames from `rgb_array`, recorded videos and CarRacing's observations are still the 2D drawings.

## Pixel Observations

``AddRenderObservation`` replaces observations with the rendered frame, as a `Box(0, 255, [H, W, 3], uint8)` space:

```swift
var env = try CartPole(renderMode: .rgbArray).renderObservation()
let reset = try env.reset(seed: 0)   // reset.obs.shape == [400, 600, 3]
```

Only `renderOnly: true` is supported: MLX environments have single-array observations, so Gymnasium's dictionary form is not available.

## Noisy Frames

``AddWhiteNoise`` and ``ObstructView`` match Gymnasium's wrappers of the same names. Both need `rgb_array` and change what `render()` returns, so combined with ``AddRenderObservation`` they make pixel observations noisy:

- ``AddWhiteNoise`` replaces the whole frame with random pixels with probability `probabilityOfNoisePerStep`.
- ``ObstructView`` replaces `obstructedPixelsRatio` of the pixels in every frame.

```swift
var env = try AddRenderObservation(
    env: CartPole(renderMode: .rgbArray).viewObstructed(obstructedPixelsRatio: 0.2)
)
```

Pass `isNoiseGrayscale: true` for gray noise. The noise is reseeded from the reset seed.

## Collecting Frames

``RenderCollection`` gathers frames across steps. As in Gymnasium:

- `popFrames: true` (the default) makes `render()` return and clear the collection.
- `resetClean: true` (the default) clears it on reset.
- Use `takeFrames()` to drain it manually.

```swift
var env = CartPole(renderMode: .rgbArray).collectingRenders(popFrames: false)
```

### List render modes

`make` accepts Gymnasium's list modes. `render_mode: "rgb_array_list"` (or ``RenderMode/rgbArrayList``) builds the environment with `rgb_array` and wraps it in ``RenderCollection``, so `render()` returns every frame since the last call as ``RenderOutput/collection(_:)``:

```swift
var env = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array_list"])
_ = try env.reset(seed: 0)
_ = try env.step(MLXArray(Int32(0)))
if case .collection(let frames) = try env.render() {
    print(frames.count)  // 2: the reset frame and the step frame
}
```

`depth_array` and `depth_array_list` work the same way for environments that render depth frames as ``RenderOutput/depthArray(_:)`` (an `MLXArray` of shape `[height, width]`). No bundled environment renders depth; the modes are there for custom environments.

## Topics

### Video

- ``RecordVideo``
- ``VideoFormat``
- ``VideoWriter``
- ``MP4VideoWriter``
- ``GIFVideoWriter``

### Live Rendering

- ``HumanRendering``
- ``FrameStream``
- ``FrameStreamView``

### Frame Wrappers

- ``AddRenderObservation``
- ``RenderCollection``
- ``AddWhiteNoise``
- ``ObstructView``
- ``RenderOutput``
