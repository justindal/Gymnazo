# Contributing

Bug reports, fixes and new environments are welcome. For a larger change, open an issue first, so the design can be discussed before you write it.

## Set up

You need a Mac with Apple silicon and Xcode. Box2D is a Git submodule, so clone with it:

```bash
git clone --recurse-submodules https://github.com/justindal/Gymnazo.git
```

In a clone without it, run `git submodule update --init`.

Open the folder in Xcode, or build from the command line:

```bash
xcodebuild build \
  -scheme Gymnazo-Package \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath DerivedData \
  -skipPackagePluginValidation
```

`swift build` also works with Xcode 27.3 or later. It doesn't compile the tests.

## Test

Run the tests one at a time, as the pull request check does:

```bash
xcodebuild test \
  -scheme Gymnazo-Package \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath DerivedData \
  -skipPackagePluginValidation \
  -parallel-testing-enabled NO
```

Add `-only-testing:GymnazoTests/BoxSpaceTests` to run one suite. A fix needs a test that fails without it.

MLX doesn't run in the iOS Simulator, so test on a Mac or a device.

## Documentation

Every Swift example in the README and the guides has to compile. After a build, check them with:

```bash
python3 Tools/check_examples.py DerivedData
```

An example that uses names from the text around it needs a hidden comment that defines them. The top of `Tools/check_examples.py` shows how.

## Code

- Format Swift code with `xcrun swift-format`. The repository has its settings.
- Throw a `GymnazoError` for a mistake that a caller can make at run time. MLX stops the process on invalid input, so check before you call it.
- Gymnazo follows Gymnasium and Stable-Baselines3. Say so in the pull request when a change differs from them on purpose.

## Pull requests

- Name branches `type/short-topic`, for example `fix/box-bounds`.
- Write commit messages and pull request titles as lowercase [conventional commits](https://www.conventionalcommits.org), for example `fix: check box bounds`. Mark a breaking change with `!`.
- Add a line to the Unreleased section of `CHANGELOG.md` when users will notice the change.
- Keep a pull request to one topic. The tests and the documented examples have to pass.
