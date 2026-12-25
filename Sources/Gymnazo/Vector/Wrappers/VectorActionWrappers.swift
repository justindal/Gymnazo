import MLX

extension VectorWrappers {
    /// Transforms actions with a closure, either on the stacked batch or per sub-environment.
    ///
    /// The batched closure receives the actions stacked on axis 0 (`[numEnvs, ...]`) and must
    /// return a batch with the same leading dimension. The per-slot form mirrors Gymnasium's
    /// `VectorizeTransformAction`.
    @MainActor
    open class TransformAction: VectorActionWrapper {
        private let batchTransform: ((MLXArray) throws -> MLXArray)?
        private let slotTransform: ((MLXArray) throws -> MLXArray)?
        private let wrappedSingleActionSpace: any Space
        private let wrappedActionSpace: any Space

        /// Creates the wrapper from a closure applied to the stacked `[numEnvs, ...]` actions.
        ///
        /// - Parameters:
        ///   - env: The vector environment to wrap.
        ///   - singleActionSpace: The action space this wrapper accepts per sub-environment.
        ///     Defaults to the inner one.
        ///   - actionSpace: The batched action space. Defaults to `singleActionSpace` batched over
        ///     `numEnvs`, or the inner batched space when neither is given.
        ///   - transform: The batched transform.
        public init(
            env: any VectorEnv,
            singleActionSpace: (any Space)? = nil,
            actionSpace: (any Space)? = nil,
            transform: @escaping (MLXArray) throws -> MLXArray
        ) {
            self.batchTransform = transform
            self.slotTransform = nil
            self.wrappedSingleActionSpace = singleActionSpace ?? env.singleActionSpace
            self.wrappedActionSpace =
                actionSpace
                ?? singleActionSpace.map { vectorBatchedSpace($0, numEnvs: env.numEnvs) }
                ?? env.actionSpace
            super.init(env: env)
        }

        /// Creates the wrapper from a closure applied to each sub-environment's action.
        ///
        /// - Parameters:
        ///   - env: The vector environment to wrap.
        ///   - singleActionSpace: The action space this wrapper accepts per sub-environment.
        ///     Defaults to the inner one.
        ///   - singleTransform: The per-action transform.
        public init(
            env: any VectorEnv,
            singleActionSpace: (any Space)? = nil,
            singleTransform: @escaping (MLXArray) throws -> MLXArray
        ) {
            self.batchTransform = nil
            self.slotTransform = singleTransform
            if let singleActionSpace {
                self.wrappedSingleActionSpace = singleActionSpace
                self.wrappedActionSpace = vectorBatchedSpace(
                    singleActionSpace,
                    numEnvs: env.numEnvs
                )
            } else {
                self.wrappedSingleActionSpace = env.singleActionSpace
                self.wrappedActionSpace = env.actionSpace
            }
            super.init(env: env)
        }

        open override var singleActionSpace: any Space { wrappedSingleActionSpace }

        open override var actionSpace: any Space { wrappedActionSpace }

        open override func actions(_ actions: [MLXArray]) throws -> [MLXArray] {
            if let slotTransform {
                return try actions.map(slotTransform)
            }
            guard let batchTransform, !actions.isEmpty else { return actions }
            let batch = MLX.stacked(actions.map(\.withoutFloat64), axis: 0)
            let transformed = try batchTransform(batch)
            return (0..<actions.count).map { transformed[$0] }
        }
    }

    /// Clips each action to the inner ``Box`` action space's bounds.
    ///
    /// Vector form of `ClipAction`. The exposed action space is left unchanged.
    @MainActor
    public final class ClipAction: TransformAction {
        /// Wraps `env`, clipping actions to its ``Box`` action space.
        public init(env: any VectorEnv) throws {
            let space = try VectorWrappers.boxActionSpace(env)
            super.init(env: env, transform: { actions in
                MLX.minimum(MLX.maximum(actions, space.low), space.high)
            })
        }
    }

    /// Rescales actions from `[sourceLow, sourceHigh]` into the inner ``Box`` action space's
    /// bounds, then clips them to those bounds.
    ///
    /// Vector form of `RescaleAction`. The exposed ``singleActionSpace`` is the source range.
    @MainActor
    public final class RescaleAction: TransformAction {
        /// The lower bound of incoming actions.
        public let sourceLow: Float
        /// The upper bound of incoming actions.
        public let sourceHigh: Float

        /// Wraps `env`, rescaling actions from `[sourceLow, sourceHigh]`.
        ///
        /// - Throws: ``GymnazoError`` when the action space is not a ``Box`` or `sourceLow >= sourceHigh`.
        public init(env: any VectorEnv, sourceLow: Float = -1.0, sourceHigh: Float = 1.0) throws {
            let space = try VectorWrappers.boxActionSpace(env)
            guard sourceLow < sourceHigh else {
                throw GymnazoError.invalidConfiguration(
                    "RescaleAction: sourceLow must be < sourceHigh"
                )
            }
            let dtype = space.dtype ?? .float32
            let sourceSpace = Box(
                low: sourceLow,
                high: sourceHigh,
                shape: space.shape ?? [],
                dtype: dtype
            )
            self.sourceLow = sourceLow
            self.sourceHigh = sourceHigh
            super.init(env: env, singleActionSpace: sourceSpace, transform: { actions in
                let srcLow = MLXArray(sourceLow).asType(dtype)
                let srcHigh = MLXArray(sourceHigh).asType(dtype)
                let scaled =
                    space.low + (actions - srcLow) * (space.high - space.low) / (srcHigh - srcLow)
                return MLX.minimum(MLX.maximum(scaled, space.low), space.high)
            })
        }
    }

    @MainActor
    static func boxActionSpace(_ env: any VectorEnv) throws -> Box {
        guard let space = env.singleActionSpace as? Box else {
            throw GymnazoError.invalidActionType(
                expected: "Box",
                actual: String(describing: type(of: env.singleActionSpace))
            )
        }
        return space
    }
}
