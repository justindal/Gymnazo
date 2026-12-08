// Stateless vector wrappers. Each delegates to a TransformAnyValueVectorEnvironment,
// which validates batches and also transforms terminal observations.

/// Clips box actions to the base action bounds before stepping.
///
/// The wrapper's action space is unbounded with the base action shape.
public actor ClipActionValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode

    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector whose actions are a box.
    ///
    /// - Parameter base: The vector to wrap.
    /// - Throws: If the base action space is not a box.
    public init(_ base: any ValueVectorEnvironment) throws {
        let bounds = try ValueVectorWrapperSupport.box(base.actionSpace, operation: "clip actions")
        let space = try ValueVectorWrapperSupport.unboundedBox(shape: bounds.shape)
        core = TransformAnyValueVectorEnvironment(
            base,
            actionSpace: AnyValueSpace(space),
            transformActions: { actions in
                try actions.map { action in
                    let tensor = try ValueVectorWrapperSupport.tensor(
                        action, in: space, role: "action"
                    )
                    let clipped = zip(tensor.elements, zip(bounds.low.elements, bounds.high.elements))
                        .map { value, range in Swift.min(Swift.max(value, range.0), range.1) }
                    return .floatTensor(try TensorValue(clipped, shape: bounds.shape))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Linearly rescales box actions from `[min, max]` to the base action bounds.
public actor RescaleActionValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// The smallest action value.
    public nonisolated let minAction: Float
    /// The largest action value.
    public nonisolated let maxAction: Float
    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector whose actions are a finite box.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - minAction: Lower bound of the wrapper's actions.
    ///   - maxAction: Upper bound of the wrapper's actions.
    /// - Throws: If the base action space is not a finite box or the bounds are invalid.
    public init(_ base: any ValueVectorEnvironment, min minAction: Float, max maxAction: Float)
        throws
    {
        try ValueVectorWrapperSupport.validateRescaleBounds(min: minAction, max: maxAction)
        let bounds = try ValueVectorWrapperSupport.finiteBox(
            base.actionSpace, operation: "rescale actions"
        )
        let space = try BoxValueSpace(low: minAction, high: maxAction, shape: bounds.shape)
        self.minAction = minAction
        self.maxAction = maxAction
        core = TransformAnyValueVectorEnvironment(
            base,
            actionSpace: AnyValueSpace(space),
            transformActions: { actions in
                try actions.map { action in
                    let tensor = try ValueVectorWrapperSupport.tensor(
                        action, in: space, role: "action"
                    )
                    guard space.containsValue(tensor) else {
                        throw GymnazoError.invalidAction(
                            "Rescaled actions must lie in [\(minAction), \(maxAction)]."
                        )
                    }
                    return .floatTensor(
                        try ValueVectorWrapperSupport.rescale(
                            tensor,
                            fromLow: space.low.elements,
                            fromHigh: space.high.elements,
                            toLow: bounds.low.elements,
                            toHigh: bounds.high.elements
                        ))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Clips rewards to optional lower and upper bounds.
public actor ClipRewardValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// The lower bound, or `nil` for none.
    public nonisolated let minReward: Double?
    /// The upper bound, or `nil` for none.
    public nonisolated let maxReward: Double?
    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector with reward clipping.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - minReward: Optional lower reward bound.
    ///   - maxReward: Optional upper reward bound.
    /// - Throws: If both bounds are supplied and minimum exceeds maximum.
    public init(
        _ base: any ValueVectorEnvironment,
        min minReward: Double? = nil,
        max maxReward: Double? = nil
    ) throws {
        try ValueWrapperTransforms.validateRewardBounds(min: minReward, max: maxReward)
        self.minReward = minReward
        self.maxReward = maxReward
        core = TransformAnyValueVectorEnvironment(
            base,
            transformRewards: { rewards in
                rewards.map { ValueWrapperTransforms.clipReward($0, min: minReward, max: maxReward) }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Flattens observations into a one-dimensional float box.
///
/// Uses the base space's ``ValueFlatteningSpace`` encoding, so discrete
/// values become one-hot segments and dictionaries flatten in sorted key order.
public actor FlattenObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode

    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector whose observation space has a fixed flat dimension.
    ///
    /// - Parameter base: The vector to wrap.
    /// - Throws: If the observation space cannot flatten to a fixed-size vector.
    public init(_ base: any ValueVectorEnvironment) throws {
        let source = base.observationSpace
        guard let dimension = source.flatDimension,
            let bounds = ValueVectorWrapperSupport.flatBounds(source)
        else {
            throw GymnazoError.unsupportedSpaceOperation(
                operation: "flatten observations",
                spaceType: source.erasedTypeName
            )
        }
        let space = try BoxValueSpace(
            low: TensorValue(bounds.low, shape: [dimension]),
            high: TensorValue(bounds.high, shape: [dimension])
        )
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: AnyValueSpace(space),
            transformObservations: { observations in
                try observations.map { observation in
                    guard case .vector(let values) = try source.flattenValue(observation) else {
                        throw GymnazoError.invalidState(
                            "A fixed-size observation did not flatten to a vector."
                        )
                    }
                    return .floatTensor(try TensorValue(values, shape: [dimension]))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Reshapes box observations without changing their elements.
public actor ReshapeObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// The shape of each reshaped observation.
    public nonisolated let shape: [Int]
    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector whose observations are a box.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - shape: Target observation shape.
    /// - Throws: If the space is not a box or the shape changes the element count.
    public init(_ base: any ValueVectorEnvironment, shape: [Int]) throws {
        let source = try ValueVectorWrapperSupport.box(
            base.observationSpace, operation: "reshape observations"
        )
        let space = try ValueWrapperTransforms.reshapedSpace(source, shape: shape)
        self.shape = shape
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: AnyValueSpace(space),
            transformObservations: { observations in
                try observations.map { observation in
                    let tensor = try ValueVectorWrapperSupport.tensor(
                        observation, in: source, role: "observation"
                    )
                    return .floatTensor(try ValueWrapperTransforms.reshape(tensor, to: shape))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Linearly rescales finite box observations to `[min, max]`.
public actor RescaleObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// The lower bound observations are rescaled to.
    public nonisolated let minObservation: Float
    /// The upper bound observations are rescaled to.
    public nonisolated let maxObservation: Float
    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector whose observations are a finite box.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - minObservation: Lower bound of rescaled observations.
    ///   - maxObservation: Upper bound of rescaled observations.
    /// - Throws: If the space is not a finite box or the bounds are invalid.
    public init(
        _ base: any ValueVectorEnvironment,
        min minObservation: Float,
        max maxObservation: Float
    ) throws {
        try ValueVectorWrapperSupport.validateRescaleBounds(min: minObservation, max: maxObservation)
        let source = try ValueVectorWrapperSupport.finiteBox(
            base.observationSpace, operation: "rescale observations"
        )
        let space = try BoxValueSpace(
            low: minObservation, high: maxObservation, shape: source.shape
        )
        self.minObservation = minObservation
        self.maxObservation = maxObservation
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: AnyValueSpace(space),
            transformObservations: { observations in
                try observations.map { observation in
                    let tensor = try ValueVectorWrapperSupport.tensor(
                        observation, in: source, role: "observation"
                    )
                    return .floatTensor(
                        try ValueVectorWrapperSupport.rescale(
                            tensor,
                            fromLow: source.low.elements,
                            fromHigh: source.high.elements,
                            toLow: space.low.elements,
                            toHigh: space.high.elements
                        ))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Converts each observation to a new representation and space.
///
/// The vector counterpart of ``DtypeObservationValueEnvironment``.
public actor DtypeObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode

    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector with a per-observation conversion.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - observationSpace: Space of the converted observations.
    ///   - transform: Converts one observation; also applied to terminal observations.
    public init(
        _ base: any ValueVectorEnvironment,
        observationSpace: AnyValueSpace,
        transform: @escaping @Sendable (SpaceValue) throws -> SpaceValue
    ) {
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: observationSpace,
            transformObservations: { try $0.map(transform) }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}

/// Keeps selected keys of dictionary observations or indices of tuple observations.
public actor FilterObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode

    private let core: TransformAnyValueVectorEnvironment

    /// Wraps a vector with dictionary observations.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - keys: Dictionary keys to retain.
    /// - Throws: If the space is not a dictionary or keys are duplicated or unknown.
    public init(_ base: any ValueVectorEnvironment, keys: [String]) throws {
        guard let source = base.observationSpace.typedSpace(as: DictionaryValueSpace.self) else {
            throw GymnazoError.unsupportedSpaceOperation(
                operation: "filter observation keys",
                spaceType: base.observationSpace.erasedTypeName
            )
        }
        let space = try ValueWrapperTransforms.filteredSpace(source, keys: keys)
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: AnyValueSpace(space),
            transformObservations: { observations in
                try observations.map { observation in
                    guard let value = source.decodeValue(observation) else {
                        throw GymnazoError.invalidState("A vector observation is not a dictionary.")
                    }
                    return .dictionary(ValueWrapperTransforms.filter(value, keys: keys))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Wraps a vector with tuple observations.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - indices: Tuple indices to retain.
    /// - Throws: If the space is not a tuple or indices are duplicated or out of range.
    public init(_ base: any ValueVectorEnvironment, indices: [Int]) throws {
        guard let source = base.observationSpace.typedSpace(as: TupleValueSpace.self) else {
            throw GymnazoError.unsupportedSpaceOperation(
                operation: "filter observation indices",
                spaceType: base.observationSpace.erasedTypeName
            )
        }
        let space = try ValueWrapperTransforms.filteredSpace(source, indices: indices)
        core = TransformAnyValueVectorEnvironment(
            base,
            observationSpace: AnyValueSpace(space),
            transformObservations: { observations in
                try observations.map { observation in
                    guard let value = source.decodeValue(observation) else {
                        throw GymnazoError.invalidState("A vector observation is not a tuple.")
                    }
                    return .tuple(ValueWrapperTransforms.filter(value, indices: indices))
                }
            }
        )
        (self.numEnvs, self.observationSpace, self.actionSpace, self.autoresetMode) =
            Self.adopt(core)
    }

    /// Resets the wrapped vector.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The transformed reset result.
    /// - Throws: If the base reset or a transform fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try await core.reset(seed: seed, options: options)
    }

    /// Steps the wrapped vector.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The transformed step result.
    /// - Throws: If the base step or a transform fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try await core.step(actions)
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try await core.close()
    }

    private static func adopt(
        _ core: TransformAnyValueVectorEnvironment
    ) -> (Int, AnyValueSpace, AnyValueSpace, AutoresetMode) {
        (core.numEnvs, core.observationSpace, core.actionSpace, core.autoresetMode)
    }
}
