import MLX

/// A failed check from ``Gymnazo/checkEnv(_:skipRenderCheck:skipCloseCheck:)``.
public struct EnvCheckError: Error, Sendable, Equatable, CustomStringConvertible {
    /// What the environment did wrong.
    public let message: String

    /// Creates an error with a description of the failed check.
    public init(_ message: String) {
        self.message = message
    }

    public var description: String { message }
}

extension Gymnazo {
    /// Checks that an environment follows the Gymnazo API, like Gymnasium's `check_env`.
    ///
    /// Use it while writing a custom environment. It goes further than the passive
    /// checker that `make` adds:
    ///
    /// - reset and step return observations inside the observation space, finite
    ///   rewards, and work with and without a seed and options;
    /// - resetting twice with the same seed, then taking the same action, gives the
    ///   same observations, rewards and flags (skipped when `spec.nondeterministic`);
    /// - an observation the environment already returned isn't changed by a later
    ///   reset or step, so callers can keep it;
    /// - an ``EnvInfoKey/actionMask`` in the info has a flag for each action and allows at least one
    ///   until the episode terminates;
    /// - the render mode is one the spec's metadata lists, and `render()` returns the
    ///   kind of output the mode promises;
    /// - `close()` can be called twice.
    ///
    /// Problems that are allowed but worth fixing come back as warnings. The check
    /// resets and steps the environment, so pass a fresh one.
    ///
    /// - Parameters:
    ///   - env: The environment to check. Pass the unwrapped environment where you can.
    ///   - skipRenderCheck: Skip the render checks.
    ///   - skipCloseCheck: Skip the close check, leaving the environment open.
    /// - Returns: Warnings about allowed but questionable behavior.
    /// - Throws: ``EnvCheckError`` for the first failed check, or the environment's own error.
    @discardableResult
    public static func checkEnv(
        _ env: any Env,
        skipRenderCheck: Bool = false,
        skipCloseCheck: Bool = false
    ) throws -> [String] {
        var checker = EnvAPIChecker(env: env)
        try checker.run(skipRenderCheck: skipRenderCheck, skipCloseCheck: skipCloseCheck)
        return checker.warnings
    }
}

struct EnvAPIChecker {
    var env: any Env
    var warnings: [String] = []

    private let seed: UInt64 = 123

    init(env: any Env) {
        self.env = env
    }

    mutating func run(skipRenderCheck: Bool, skipCloseCheck: Bool) throws {
        if env is any Wrapper {
            warnings.append(
                "The environment is wrapped; checkEnv works best on the base environment (env.unwrapped)."
            )
        }
        checkSpaces()
        try checkReset()
        try checkStep()
        if !skipRenderCheck {
            try checkRender()
        }
        if !skipCloseCheck {
            env.close()
            env.close()
        }
    }

    // MARK: Spaces

    private mutating func checkSpaces() {
        if let box = boxSpace(from: env.actionSpace), box.isBounded(manner: "both") {
            let low = box.low.asType(.float32).asArray(Float.self)
            let high = box.high.asType(.float32).asArray(Float.self)
            if zip(low, high).contains(where: { $0 != -$1 }) {
                warnings.append(
                    "The Box action space is not symmetric; most algorithms expect [-1, 1]. "
                        + "Consider RescaleAction."
                )
            }
        }
        if let box = boxSpace(from: env.actionSpace), !box.isBounded(manner: "both") {
            warnings.append("The Box action space is unbounded; agents can't sample it uniformly.")
        }
    }

    // MARK: Reset

    private mutating func checkReset() throws {
        let first = try env.reset(seed: seed, options: nil)
        try requireObservation(first.obs, from: "reset(seed:)")
        let kept = snapshot(first.obs)

        let unseeded = try env.reset(seed: nil, options: nil)
        try requireObservation(unseeded.obs, from: "reset() without a seed")

        let withOptions = try env.reset(seed: nil, options: [:])
        try requireObservation(withOptions.obs, from: "reset(options:) with empty options")

        let second = try env.reset(seed: seed, options: nil)
        try requireObservation(second.obs, from: "reset(seed:)")

        guard snapshot(first.obs) == kept else {
            throw EnvCheckError(
                "A later reset changed an observation that reset returned earlier; return a fresh array each time."
            )
        }
        if !isNondeterministic, snapshot(second.obs) != kept {
            throw EnvCheckError(
                "reset(seed: \(seed)) gave different observations on two calls; seeding must make reset deterministic."
            )
        }
    }

    // MARK: Step

    private mutating func checkStep() throws {
        let start = try env.reset(seed: seed, options: nil)
        let kept = snapshot(start.obs)
        let action = env.actionSpace.sample(key: MLX.key(seed))
        guard env.actionSpace.contains(action) else {
            throw EnvCheckError("A sample of the action space is not contained in the action space.")
        }

        let first = try env.step(action)
        try requireStep(first)
        try checkActionMasks(reset: start, step: first)
        guard snapshot(start.obs) == kept else {
            throw EnvCheckError(
                "step changed the observation that reset returned; return a fresh array each time."
            )
        }

        let firstObservation = snapshot(first.obs)
        _ = try env.reset(seed: seed, options: nil)
        let second = try env.step(action)
        try requireStep(second)

        guard !isNondeterministic else { return }
        guard snapshot(second.obs) == firstObservation else {
            throw EnvCheckError(
                "The same seed and action gave different observations; step must be deterministic after a seeded reset."
            )
        }
        guard second.reward == first.reward,
            second.terminated == first.terminated,
            second.truncated == first.truncated
        else {
            throw EnvCheckError(
                "The same seed and action gave a different reward or episode flags; step must be deterministic."
            )
        }
    }

    private mutating func checkActionMasks(reset: Reset, step: Step) throws {
        let resetHasMask = reset.info[EnvInfoKey.actionMask] != nil
        let stepHasMask = step.info[EnvInfoKey.actionMask] != nil
        guard resetHasMask || stepHasMask else { return }
        guard let actions = env.actionSpace as? Discrete else {
            warnings.append("Agents only follow the action mask of a Discrete action space.")
            return
        }
        do {
            _ = try reset.info.actionMask(count: actions.n)
            _ = try step.info.actionMask(count: actions.n, terminated: step.terminated)
        } catch let error as GymnazoError {
            throw EnvCheckError(error.errorDescription ?? "The action mask is invalid.")
        }
        if resetHasMask != stepHasMask, !step.terminated {
            warnings.append(
                "Only one of reset and step reports an action mask, so agents miss it after the other."
            )
        }
    }

    private func requireStep(_ step: Step) throws {
        try requireObservation(step.obs, from: "step(_:)")
        guard step.reward.isFinite else {
            throw EnvCheckError("step(_:) returned a reward of \(step.reward); rewards must be finite.")
        }
    }

    // MARK: Render

    private mutating func checkRender() throws {
        let metadata = env.spec?.metadata
        if let metadata, !metadata.renderModes.isEmpty, metadata.renderFPS == nil {
            warnings.append("The metadata lists render modes but no renderFPS.")
        }
        guard let mode = env.renderMode else {
            warnings.append("No render mode is set, so the render checks were skipped.")
            return
        }
        if let metadata, !metadata.renderModes.isEmpty, !metadata.renderModes.contains(mode) {
            throw EnvCheckError(
                "The render mode \(mode.rawValue) is not in the metadata's render modes "
                    + "(\(metadata.renderModes.map(\.rawValue).joined(separator: ", ")))."
            )
        }
        if metadata == nil {
            warnings.append("The environment has no spec, so its render modes couldn't be checked.")
        }

        _ = try env.reset(seed: seed, options: nil)
        let output = try env.render()
        switch mode {
        case .ansi:
            guard case .ansi = output else {
                throw EnvCheckError("render() in ansi mode must return .ansi text.")
            }
        case .rgbArray, .statePixels:
            #if canImport(CoreGraphics)
                guard output?.image != nil else {
                    throw EnvCheckError("render() in \(mode.rawValue) mode must return an image.")
                }
            #endif
        case .depthArray:
            guard case .depthArray = output else {
                throw EnvCheckError("render() in depth_array mode must return .depthArray.")
            }
        case .rgbArrayList, .depthArrayList:
            guard case .collection = output else {
                throw EnvCheckError("render() in \(mode.rawValue) mode must return a .collection of frames.")
            }
        case .human:
            break
        }
    }

    // MARK: Helpers

    private var isNondeterministic: Bool {
        env.spec?.nondeterministic == true
    }

    private func requireObservation(_ observation: MLXArray, from call: String) throws {
        guard env.observationSpace.contains(observation) else {
            throw EnvCheckError(
                "\(call) returned an observation outside the observation space (shape \(observation.shape), "
                    + "dtype \(observation.dtype))."
            )
        }
    }

    /// The observation's shape and values, copied out of MLX so later changes show up.
    private func snapshot(_ observation: MLXArray) -> Snapshot {
        Snapshot(
            shape: observation.shape,
            values: observation.asType(.float32).reshaped([-1]).asArray(Float.self)
        )
    }

    private struct Snapshot: Equatable {
        let shape: [Int]
        let values: [Float]

        static func == (lhs: Snapshot, rhs: Snapshot) -> Bool {
            lhs.shape == rhs.shape
                && zip(lhs.values, rhs.values).allSatisfy { $0 == $1 || ($0.isNaN && $1.isNaN) }
                && lhs.values.count == rhs.values.count
        }
    }
}
