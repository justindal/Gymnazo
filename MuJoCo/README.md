# GymnazoMuJoCo

[MuJoCo](https://mujoco.org) environments for Gymnazo, in a package of their own so that apps that
don't use them don't download or link MuJoCo.

This is a trial with one environment, `InvertedPendulum` (also registered as
`InvertedPendulum-v5`). It follows Gymnasium's `InvertedPendulum-v5`, and its tests replay
trajectories recorded from Gymnasium.

## Setup

MuJoCo has no Swift package, so build it once. The script needs Xcode and
[CMake](https://cmake.org), and takes a few minutes:

```bash
MuJoCo/Scripts/build-mujoco.sh
```

It writes `MuJoCo/Frameworks/mujoco.xcframework` for macOS, iOS and the iOS simulator. Then add the
`MuJoCo` folder to your app as a local package.

Xcode embeds the framework in apps. A command-line tool built with `xcodebuild` doesn't find it on
its own, so run the tool with `DYLD_FRAMEWORK_PATH` set to its build folder.

## Use

```swift
import Gymnazo
import GymnazoMuJoCo

await GymnazoMuJoCo.register()
var env = try await Gymnazo.make("InvertedPendulum-v5", renderMode: .human)
```

`MuJoCoView` shows the scene that `render()` returns in the `human` mode, as a live RealityKit view:

```swift
if case .other(let frame) = try env.render(), let scene = frame as? MuJoCoScene {
    self.scene = scene   // shown by MuJoCoView(scene: scene)
}
```

The `rgb_array` mode draws a 600 × 400 image with RealityKit too. RealityKit draws on the main
thread only, so a call from another thread waits for the main thread. Never block the main thread
on code that renders frames.

## Test

```bash
cd MuJoCo
xcodebuild test -scheme GymnazoMuJoCo -destination 'platform=macOS,arch=arm64' \
  -skipPackagePluginValidation -parallel-testing-enabled NO
```

## Licenses

MuJoCo is licensed under Apache 2.0. The script collects its license and those of the libraries it
contains in `mujoco.xcframework/LICENSES.txt`; include them when you ship an app.
`inverted_pendulum.xml` comes from [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
(MIT).
