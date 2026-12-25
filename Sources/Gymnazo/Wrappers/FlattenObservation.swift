import MLX

/// An observation wrapper that flattens observations into a 1D tensor.
///
/// This wrapper only supports environments whose observation space flattens to a ``Box`` via
///   ``flatten_space(_:)``. In particular, ``SequenceSpace`` and ``Graph`` preserve structure under `flatten_space`.
public struct FlattenObservation: Wrapper {
    public var env: any Env
    public let observationSpace: any Space
    public var actionSpace: any Space { env.actionSpace }

    private let baseSpace: any Space

    /// Creates the wrapper and computes the flattened observation space.
    public init(env: any Env) throws {
        self.env = env
        self.baseSpace = env.observationSpace
        self.observationSpace = try Self.transformedSpace(env.observationSpace)
    }

    /// Returns the flattened ``Box`` for `space`.
    ///
    /// - Throws: ``GymnazoError/invalidObservationSpace`` when `space` doesn't flatten to a ``Box``.
    public static func transformedSpace(_ space: any Space) throws -> Box {
        guard let box = try flattenSpaceToBox(space) else {
            throw GymnazoError.invalidObservationSpace
        }
        return box
    }

    /// Flattens one observation sampled from `space`.
    public static func transform(_ observation: MLXArray, from space: any Space) throws -> MLXArray {
        if let box = space as? Box {
            return observation.reshaped([-1]).asType(box.dtype ?? .float32)
        }
        // Composite samples arrive packed in one array, but `flatten` takes them apart by structure.
        let isComposite = space is Dict || space is Tuple || space is OneOf
        let sample: Any = isComposite ? try unpackSample(observation, space: space) : observation
        let flattened = try flatten(space: space, sample: sample)
        guard let flatObs = flattened as? MLXArray else {
            throw GymnazoError.invalidObservationType(
                expected: String(describing: MLXArray.self),
                actual: String(describing: type(of: flattened))
            )
        }
        return flatObs
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: try Self.transform(result.obs, from: baseSpace), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: try Self.transform(result.obs, from: baseSpace),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }
}
