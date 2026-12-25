import MLX

/// Clips actions to the Box action space bounds before passing to the inner environment.
public final class ClipAction: ActionWrapper {
    /// Clips `action` to the bounds of the wrapped ``Box`` action space.
    public override func action(_ action: MLXArray) throws -> MLXArray {
        guard let space = env.actionSpace as? Box else {
            throw GymnazoError.invalidActionType(
                expected: "Box",
                actual: String(describing: type(of: env.actionSpace))
            )
        }
        let clippedLow = MLX.maximum(action.withoutFloat64, space.low)
        let clipped = MLX.minimum(clippedLow, space.high)
        return clipped
    }
}

/// Rescales actions from a source range (default [-1, 1]) into the Box action space bounds.
///
/// The wrapper's ``actionSpace`` is a Box with the source range.
public final class RescaleAction: ActionWrapper {
    private let srcLow: Float
    private let srcHigh: Float
    private let sourceSpace: any Space

    public override var actionSpace: any Space { sourceSpace }

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - sourceLow: Lower bound of the incoming action range.
    ///   - sourceHigh: Upper bound of the incoming action range.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` unless `sourceLow < sourceHigh`,
    ///   since the rescaling has no inverse when they are equal.
    public init(env: any Env, sourceLow: Float = -1.0, sourceHigh: Float = 1.0) throws {
        guard sourceLow < sourceHigh else {
            throw GymnazoError.invalidConfiguration(
                "RescaleAction: sourceLow must be < sourceHigh, got \(sourceLow) and \(sourceHigh)."
            )
        }
        self.srcLow = sourceLow
        self.srcHigh = sourceHigh
        self.sourceSpace = Self.sourceSpace(of: env, low: sourceLow, high: sourceHigh)
        super.init(env: env)
    }

    /// Wraps `env`, rescaling actions from `[-1, 1]`.
    public required init(env: any Env) {
        self.srcLow = -1.0
        self.srcHigh = 1.0
        self.sourceSpace = Self.sourceSpace(of: env, low: -1.0, high: 1.0)
        super.init(env: env)
    }

    private static func sourceSpace(of env: any Env, low: Float, high: Float) -> any Space {
        guard let space = env.actionSpace as? Box else { return env.actionSpace }
        return Box(
            low: low,
            high: high,
            shape: space.shape ?? space.low.shape,
            dtype: space.dtype ?? .float32
        )
    }

    /// Rescales `action` from the source range to the wrapped ``Box`` action space bounds.
    public override func action(_ action: MLXArray) throws -> MLXArray {
        guard let space = env.actionSpace as? Box else {
            throw GymnazoError.invalidActionType(
                expected: "Box",
                actual: String(describing: type(of: env.actionSpace))
            )
        }
        let srcLowArr = MLXArray(srcLow).asType(space.dtype ?? .float32)
        let srcHighArr = MLXArray(srcHigh).asType(space.dtype ?? .float32)
        let spanSrc = srcHighArr - srcLowArr
        let spanTgt = space.high - space.low
        let scaled = space.low + (action.withoutFloat64 - srcLowArr) * spanTgt / spanSrc
        let clippedLow = MLX.maximum(scaled, space.low)
        let clipped = MLX.minimum(clippedLow, space.high)
        return clipped
    }
}
