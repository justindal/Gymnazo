import MLX

// Single-environment wrappers, aliased so the nested vector types of the same name can refer to
// them. (`Gymnazo.FlattenObservation` would resolve to the `Gymnazo` enum, not the module.)
typealias SingleFlattenObservation = FlattenObservation
typealias SingleResizeObservation = ResizeObservation
typealias SingleGrayscaleObservation = GrayscaleObservation
typealias SingleReshapeObservation = ReshapeObservation
typealias SingleRescaleObservation = RescaleObservation
typealias SingleDtypeObservation = DtypeObservation

extension VectorWrappers {
    /// Transforms observations with a closure, either on the whole batch or per sub-environment.
    ///
    /// The batched form mirrors Gymnasium's vector `TransformObservation`; the per-slot form mirrors
    /// `VectorizeTransformObservation`. Terminal observations in `info["final_observation"]` are
    /// transformed too.
    @MainActor
    open class TransformObservation: VectorObservationWrapper {
        private let batchTransform: ((MLXArray) throws -> MLXArray)?
        private let slotTransform: ((MLXArray) throws -> MLXArray)?
        private let wrappedSingleObservationSpace: any Space
        private let wrappedObservationSpace: any Space

        /// Creates the wrapper from a closure applied to the `[numEnvs, ...]` observation batch.
        ///
        /// - Parameters:
        ///   - env: The vector environment to wrap.
        ///   - singleObservationSpace: The transformed single-environment space. Defaults to the
        ///     inner one.
        ///   - observationSpace: The transformed batched space. Defaults to `singleObservationSpace`
        ///     batched over `numEnvs`, or the inner batched space when neither is given.
        ///   - transform: The batched transform.
        public init(
            env: any VectorEnv,
            singleObservationSpace: (any Space)? = nil,
            observationSpace: (any Space)? = nil,
            transform: @escaping (MLXArray) throws -> MLXArray
        ) {
            self.batchTransform = transform
            self.slotTransform = nil
            self.wrappedSingleObservationSpace =
                singleObservationSpace ?? env.singleObservationSpace
            self.wrappedObservationSpace =
                observationSpace
                ?? singleObservationSpace.map { vectorBatchedSpace($0, numEnvs: env.numEnvs) }
                ?? env.observationSpace
            super.init(env: env)
        }

        /// Creates the wrapper from a closure applied to each sub-environment's observation.
        ///
        /// - Parameters:
        ///   - env: The vector environment to wrap.
        ///   - singleObservationSpace: The transformed single-environment space. Defaults to the
        ///     inner one.
        ///   - singleTransform: The per-observation transform.
        public init(
            env: any VectorEnv,
            singleObservationSpace: (any Space)? = nil,
            singleTransform: @escaping (MLXArray) throws -> MLXArray
        ) {
            self.batchTransform = nil
            self.slotTransform = singleTransform
            if let singleObservationSpace {
                self.wrappedSingleObservationSpace = singleObservationSpace
                self.wrappedObservationSpace = vectorBatchedSpace(
                    singleObservationSpace,
                    numEnvs: env.numEnvs
                )
            } else {
                self.wrappedSingleObservationSpace = env.singleObservationSpace
                self.wrappedObservationSpace = env.observationSpace
            }
            super.init(env: env)
        }

        open override var singleObservationSpace: any Space { wrappedSingleObservationSpace }

        open override var observationSpace: any Space { wrappedObservationSpace }

        open override func observations(_ observations: MLXArray) throws -> MLXArray {
            if let slotTransform {
                let count = observations.dim(0)
                var transformed: [MLXArray] = []
                transformed.reserveCapacity(count)
                for index in 0..<count {
                    transformed.append(try slotTransform(observations[index]))
                }
                return MLX.stacked(transformed, axis: 0)
            }
            return try batchTransform?(observations) ?? observations
        }

        open override func finalObservation(_ observation: MLXArray) throws -> MLXArray {
            if let slotTransform {
                return try slotTransform(observation)
            }
            return try super.finalObservation(observation)
        }
    }

    /// Flattens each sub-environment's observation. Vector form of `FlattenObservation`.
    @MainActor
    public final class FlattenObservation: TransformObservation {
        /// Wraps `env`, flattening each observation.
        public init(env: any VectorEnv) throws {
            let base = env.singleObservationSpace
            let space = try SingleFlattenObservation.transformedSpace(base)
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                try SingleFlattenObservation.transform($0, from: base)
            })
        }
    }

    /// Resizes each `[H, W, ...]` image observation. Vector form of `ResizeObservation`.
    @MainActor
    public final class ResizeObservation: TransformObservation {
        /// The height of resized observations.
        public let targetHeight: Int
        /// The width of resized observations.
        public let targetWidth: Int

        /// Wraps `env`, resizing each observation to `shape` (height, width).
        public init(env: any VectorEnv, shape: (Int, Int)) throws {
            let space = try SingleResizeObservation.transformedSpace(
                env.singleObservationSpace,
                shape: shape
            )
            let dtype = space.dtype ?? .uint8
            self.targetHeight = shape.0
            self.targetWidth = shape.1
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                SingleResizeObservation.transform($0, shape: shape, dtype: dtype)
            })
        }
    }

    /// Converts each `[H, W, 3]` RGB observation to grayscale.
    /// Vector form of `GrayscaleObservation`.
    @MainActor
    public final class GrayscaleObservation: TransformObservation {
        /// Whether observations keep a trailing channel dimension of size 1.
        public let keepDim: Bool

        /// Wraps `env`, converting each observation to grayscale.
        public init(env: any VectorEnv, keepDim: Bool = false) throws {
            let space = try SingleGrayscaleObservation.transformedSpace(
                env.singleObservationSpace,
                keepDim: keepDim
            )
            let dtype = space.dtype ?? .uint8
            self.keepDim = keepDim
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                SingleGrayscaleObservation.transform($0, keepDim: keepDim, dtype: dtype)
            })
        }
    }

    /// Reshapes each observation. Vector form of `ReshapeObservation`.
    @MainActor
    public final class ReshapeObservation: TransformObservation {
        /// The shape of each reshaped observation.
        public let shape: [Int]

        /// Wraps `env`, reshaping each observation to `shape`.
        public init(env: any VectorEnv, shape: [Int]) throws {
            let space = try SingleReshapeObservation.transformedSpace(
                env.singleObservationSpace,
                shape: shape
            )
            self.shape = shape
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                SingleReshapeObservation.transform($0, shape: shape)
            })
        }
    }

    /// Affinely rescales each observation into `[minObs, maxObs]`.
    /// Vector form of `RescaleObservation`.
    @MainActor
    public final class RescaleObservation: TransformObservation {
        /// The lower bound observations are rescaled to.
        public let minObs: MLXArray
        /// The upper bound observations are rescaled to.
        public let maxObs: MLXArray

        /// Wraps `env`, rescaling each observation into `[minObs, maxObs]`.
        public init(env: any VectorEnv, minObs: MLXArray, maxObs: MLXArray) throws {
            guard let source = env.singleObservationSpace as? Box else {
                throw GymnazoError.invalidObservationSpace
            }
            let space = try SingleRescaleObservation.transformedSpace(
                source,
                minObs: minObs,
                maxObs: maxObs
            )
            self.minObs = minObs
            self.maxObs = maxObs
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                SingleRescaleObservation.transform(
                    $0,
                    from: source,
                    minObs: minObs,
                    maxObs: maxObs
                )
            })
        }

        /// Wraps `env`, rescaling each observation into `[minObs, maxObs]`.
        public convenience init(env: any VectorEnv, minObs: Float, maxObs: Float) throws {
            try self.init(env: env, minObs: MLXArray(minObs), maxObs: MLXArray(maxObs))
        }
    }

    /// Casts each observation to `dtype`. Vector form of `DtypeObservation`.
    @MainActor
    public final class DtypeObservation: TransformObservation {
        /// The data type of converted observations.
        public let dtype: DType

        /// Wraps `env`, casting each observation to `dtype`.
        public init(env: any VectorEnv, dtype: DType) throws {
            let space = try SingleDtypeObservation.transformedSpace(
                env.singleObservationSpace,
                dtype: dtype
            )
            self.dtype = dtype
            super.init(env: env, singleObservationSpace: space, singleTransform: {
                SingleDtypeObservation.transform($0, dtype: dtype)
            })
        }
    }

    /// Normalizes observations to roughly zero mean and unit variance with running statistics.
    ///
    /// The statistics are shared across sub-environments and updated with each observation batch
    /// (including the reset batch) while ``updateRunningMean`` is `true`. Observations are
    /// normalized as `(obs - mean) / (std + epsilon)`, like `NormalizeObservation`.
    /// Terminal observations in `info["final_observation"]` are normalized with the current
    /// statistics but never update them.
    @MainActor
    public final class NormalizeObservation: VectorObservationWrapper {
        /// Added to the standard deviation to avoid division by zero.
        public let epsilon: Float

        /// Whether new observations update the running statistics. Set to `false` for evaluation.
        public var updateRunningMean: Bool = true

        /// The running observation statistics.
        public let runningMeanStd: RunningMeanStdMLX

        /// Wraps `env`, normalizing its observations.
        ///
        /// - Throws: ``GymnazoError/invalidObservationSpace`` when the observation space has no shape.
        public init(env: any VectorEnv, epsilon: Float = 1e-8) throws {
            guard let shape = env.singleObservationSpace.shape else {
                throw GymnazoError.invalidObservationSpace
            }
            self.epsilon = epsilon
            self.runningMeanStd = RunningMeanStdMLX(shape: shape)
            super.init(env: env)
        }

        public override func observations(_ observations: MLXArray) throws -> MLXArray {
            if updateRunningMean {
                runningMeanStd.update(batch: observations)
            }
            return normalize(observations)
        }

        public override func finalObservation(_ observation: MLXArray) throws -> MLXArray {
            normalize(observation)
        }

        private func normalize(_ observation: MLXArray) -> MLXArray {
            (observation - runningMeanStd.mean) / (runningMeanStd.std + epsilon)
        }
    }
}
