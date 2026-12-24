import MLX
import MLXNN

/// A ``Model`` that predicts actions.
public protocol Policy: Model {
    /// The features extractor. Unlike ``Model/featuresExtractor``, a policy always has one.
    var featuresExtractor: any FeaturesExtractor { get }
    /// For continuous actions, whether the output is squashed with `tanh`. Defaults to `false`.
    var squashOutput: Bool { get }

    /// Returns actions for already extracted features.
    func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray
    /// Returns actions for an observation, rescaled and clipped to a ``Box`` action space.
    func predict(observation: MLXArray, deterministic: Bool) -> MLXArray
    /// Returns actions for a dictionary observation, rescaled and clipped to a ``Box`` action space.
    func predict(observation: [String: MLXArray], deterministic: Bool) -> MLXArray
}

extension Policy {
    public var squashOutput: Bool { false }

    public func predict(
        observation: MLXArray,
        deterministic: Bool = false
    ) -> MLXArray {
        setTrainingMode(false)

        let features = extractFeatures(
            obs: observation,
            featuresExtractor: featuresExtractor
        )

        let actions = self(
            features,
            deterministic: deterministic
        )

        return actionsInSpace(actions)
    }

    public func predict(
        observation: [String: MLXArray],
        deterministic: Bool = false
    ) -> MLXArray {
        setTrainingMode(false)

        guard let dictExtractor = featuresExtractor as? any DictFeaturesExtractor else {
            preconditionFailure(
                "predict(observation: [String: MLXArray]) requires a DictFeaturesExtractor")
        }

        let features = extractFeatures(
            obs: observation,
            featuresExtractor: dictExtractor
        )

        let actions = self(
            features,
            deterministic: deterministic
        )

        return actionsInSpace(actions)
    }

    /// Rescales squashed actions to a ``Box`` action space, and clips all actions to it.
    func actionsInSpace(_ actions: MLXArray) -> MLXArray {
        guard let box = boxSpace(from: actionSpace) else { return actions }
        guard squashOutput else { return MLX.clip(actions, min: box.low, max: box.high) }
        let unscaled = box.low + (0.5 * (actions + 1.0) * (box.high - box.low))
        return MLX.clip(unscaled, min: box.low, max: box.high)
    }

    /// Rescale the action from [low, high] to [-1, 1].
    ///
    /// - Parameter action: Action to scale.
    /// - Returns: Scaled action in [-1, 1].
    public func scaleAction(_ action: MLXArray) throws -> MLXArray {
        guard let box = boxSpace(from: actionSpace) else {
            throw GymnazoError.invalidPolicyActionSpace(
                operation: "scaleAction",
                expected: "Box",
                actual: String(describing: type(of: actionSpace))
            )
        }
        let low = box.low
        let high = box.high
        let scaled = 2.0 * ((action - low) / (high - low)) - 1.0
        return MLX.clip(scaled, min: -1.0, max: 1.0)
    }

    /// Rescale the action from [-1, 1] to [low, high].
    ///
    /// - Parameter scaledAction: Action in [-1, 1] to unscale.
    /// - Returns: Unscaled action in [low, high].
    public func unscaleAction(_ scaledAction: MLXArray) throws -> MLXArray {
        guard let box = boxSpace(from: actionSpace) else {
            throw GymnazoError.invalidPolicyActionSpace(
                operation: "unscaleAction",
                expected: "Box",
                actual: String(describing: type(of: actionSpace))
            )
        }
        let low = box.low
        let high = box.high
        let unscaled = low + (0.5 * (scaledAction + 1.0) * (high - low))
        var clipped = MLX.clip(unscaled, min: low, max: high)
        if let shape = box.shape, clipped.size == shape.reduce(1, *) {
            clipped = clipped.reshaped(shape)
        }
        return clipped
    }
}

/// Throws when a ``Box`` action space has an infinite bound.
///
/// Policies that squash actions to `[-1, 1]` rescale them with the bounds, which would give NaN.
func requireFiniteActionBounds(_ actionSpace: any Space) throws {
    guard let box = boxSpace(from: actionSpace) else { return }
    let bounds = [box.low, box.high].flatMap { $0.asType(.float32).asArray(Float.self) }
    guard bounds.allSatisfy(\.isFinite) else {
        throw GymnazoError.invalidConfiguration("The action space must have finite bounds.")
    }
}

/// Orthogonal weight initialization (used in PPO and A2C).
///
/// Initializes Linear and Conv2d layers with orthogonal weights.
/// Uses QR decomposition to generate orthogonal matrices.
///
/// - Parameters:
///   - module: The module to initialize.
///   - gain: The scaling factor for the weights.
public func initWeightsOrthogonal(
    _ module: Module,
    gain: Float = 1.0,
    key: MLXArray? = nil
) throws {
    if let linear = module as? Linear {
        let shape = linear.weight.shape
        let rows = shape[0]
        let cols = shape[1]

        let random = MLX.normal([max(rows, cols), max(rows, cols)], key: key, stream: .cpu)
        let (q, _) = MLXLinalg.qr(random, stream: .cpu)

        let orthogonal = q[0..<rows, 0..<cols] * gain

        var params: [String: MLXArray] = ["weight": orthogonal]
        if linear.bias != nil {
            params["bias"] = MLX.zeros([rows])
        }

        try linear.update(
            parameters: ModuleParameters.unflattened(params),
            verify: .none
        )

    } else if let conv = module as? Conv2d {
        let shape = conv.weight.shape
        let fanOut = shape[0]
        let fanIn = shape[1..<shape.count].reduce(1, *)

        let random = MLX.normal([max(fanOut, fanIn), max(fanOut, fanIn)], key: key, stream: .cpu)
        let (q, _) = MLXLinalg.qr(random, stream: .cpu)

        let orthogonal = q[0..<fanOut, 0..<fanIn].reshaped(shape) * gain

        var params: [String: MLXArray] = ["weight": orthogonal]
        if conv.bias != nil {
            params["bias"] = MLX.zeros([shape[0]])
        }
        try conv.update(
            parameters: ModuleParameters.unflattened(params),
            verify: .none
        )
    }
}
