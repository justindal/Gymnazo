import MLX

/// Makes a typed environment usable wherever an ``Env`` is accepted.
///
/// Write an environment once as a ``ValueEnvironment``, then adapt it to train a single copy, wrap
/// it, evaluate it or record it:
///
/// ```swift
/// let env = try ValueEnvAdapter(CartPoleValueEnvironment())
/// let agent = try DQN(env: env)
/// ```
///
/// Observations become `MLXArray` values in the shape and data type of ``observationSpace``.
/// ``DictionaryValueSpace``, ``TupleValueSpace`` and ``OneOfValueSpace`` values are packed into one
/// array, as in ``Dict``, ``Tuple`` and ``OneOf`` samples.
///
/// Actions aren't checked against the action space. Adapt a ``CheckedValueEnvironment`` to check
/// every action and observation.
public struct ValueEnvAdapter<Base: ValueEnvironment>: Env
where Base.ObservationSpace: SpaceValueConvertible, Base.ActionSpace: SpaceValueConvertible {
    /// The typed environment.
    public var base: Base

    public let actionSpace: any Space
    public let observationSpace: any Space
    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    /// Adapts a typed environment.
    ///
    /// - Parameters:
    ///   - base: The typed environment.
    ///   - renderMode: The mode ``Env/render()`` passes to ``ValueEnvironment/renderValue(mode:)``.
    /// - Throws: ``GymnazoError`` when a space has no counterpart for `MLXArray` values, as for
    ///   ``SequenceValueSpace``, ``GraphValueSpace`` and your own spaces, or where MLX can't run.
    public init(_ base: Base, renderMode: RenderMode? = nil) throws {
        try requireMLX()
        self.base = base
        self.renderMode = renderMode
        self.observationSpace = try arraySpace(for: base.valueObservationSpace)
        self.actionSpace = try arraySpace(for: base.valueActionSpace)
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let values = try options?.storage.map { key, value in
            (key, try SpaceValue(resetOption: value, key: key))
        }
        let result = try base.resetValue(
            seed: seed, options: values.map { Dictionary(uniqueKeysWithValues: $0) })
        return Reset(obs: try array(from: result.observation), info: Info(valueInfo: result.info))
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let value = try spaceValue(
            from: unpackSample(action.withoutFloat64, space: actionSpace), in: actionSpace)
        guard let action = base.valueActionSpace.decodeValue(value) else {
            throw GymnazoError.invalidActionType(
                expected: String(describing: Base.Action.self), actual: String(describing: value))
        }
        let result = try base.stepValue(action)
        return Step(
            obs: try array(from: result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: Info(valueInfo: result.info)
        )
    }

    @discardableResult
    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        return try base.renderValue(mode: renderMode)
    }

    public mutating func close() {
        base.close()
    }

    private func array(from observation: Base.Observation) throws -> MLXArray {
        let value = base.valueObservationSpace.encodeValue(observation)
        let sample = try arraySample(from: value, in: observationSpace)
        return try sample as? MLXArray ?? packSample(sample, space: observationSpace)
    }
}

/// Returns the space of `MLXArray` values that matches a typed space.
func arraySpace(for space: any ValueSpace) throws -> any Space {
    switch space {
    case let space as AnyValueSpace:
        return try arraySpace(for: space.erased)
    case let space as BoxValueSpace:
        return Box(
            low: MLXArray(space.low.elements, space.shape),
            high: MLXArray(space.high.elements, space.shape))
    case let space as DiscreteValueSpace:
        return Discrete(n: space.n, start: space.start)
    case let space as MultiBinaryValueSpace:
        return MultiBinary(shape: space.shape)
    case let space as MultiDiscreteValueSpace:
        return MultiDiscrete(
            MLXArray(space.nvec.elements.map(Int32.init), space.shape),
            start: MLXArray(space.start.elements.map(Int32.init), space.shape))
    case let space as TextValueSpace:
        return TextSpace(
            minLength: space.minLength, maxLength: space.maxLength, charset: space.characters)
    case let space as DictionaryValueSpace:
        return Dict(try space.spaces.mapValues { try arraySpace(for: $0) })
    case let space as TupleValueSpace:
        return Tuple(try space.spaces.map { try arraySpace(for: $0) })
    case let space as OneOfValueSpace:
        return OneOf(try space.spaces.map { try arraySpace(for: $0) })
    default:
        throw GymnazoError.invalidConfiguration(
            "\(type(of: space)) values can't be turned into arrays for an Env. "
                + "Use a box, discrete, multi-binary, multi-discrete, text, dictionary, tuple or "
                + "one-of space.")
    }
}

/// Returns `value` in the form ``packSample(_:space:)`` takes, which is an array for simple spaces.
private func arraySample(from value: SpaceValue, in space: any Space) throws -> Any {
    switch (space, value) {
    case (is Box, .floatTensor(let tensor)):
        return MLXArray(tensor.elements, tensor.shape)
    case (is Discrete, .discrete(let value)):
        return MLXArray(Int32(value))
    case (is MultiBinary, .boolTensor(let tensor)):
        return MLXArray(tensor.elements.map { $0 ? Int32(1) : 0 }, tensor.shape)
    case (is MultiDiscrete, .intTensor(let tensor)):
        return MLXArray(tensor.elements.map(Int32.init), tensor.shape)
    case (let space as TextSpace, .text(let text)) where text.count <= space.maxLength:
        let indices = try text.map { character -> Int32 in
            guard let index = space.charset.firstIndex(of: character) else {
                throw GymnazoError.observationOutsideSpace(envId: nil)
            }
            return Int32(index)
        }
        return MLXArray(indices + [Int32](repeating: -1, count: space.maxLength - indices.count))
    case (let space as Dict, .dictionary(let values)):
        return try space.spaces.reduce(into: [String: Any]()) { sample, entry in
            guard let value = values[entry.key] else {
                throw GymnazoError.missingSampleKey(entry.key)
            }
            sample[entry.key] = try arraySample(from: value, in: entry.value)
        }
    case (let space as Tuple, .tuple(let values)) where values.count == space.spaces.count:
        return try zip(values, space.spaces).map { try arraySample(from: $0, in: $1) }
    case (let space as OneOf, .tuple(let parts)):
        guard parts.count == 2, case .discrete(let index) = parts[0],
            space.spaces.indices.contains(index)
        else { throw GymnazoError.observationOutsideSpace(envId: nil) }
        return OneOfSample(
            index: index, value: try arraySample(from: parts[1], in: space.spaces[index]))
    default:
        throw GymnazoError.observationOutsideSpace(envId: nil)
    }
}

/// Returns the typed value of a sample from ``unpackSample(_:space:)``.
private func spaceValue(from sample: Any, in space: any Space) throws -> SpaceValue {
    switch (space, sample) {
    case (is Box, let array as MLXArray):
        return .floatTensor(
            try TensorValue(array.asType(.float32).asArray(Float.self), shape: array.shape))
    case (is Discrete, let array as MLXArray):
        return .discrete(Int(array.singletonValue(Int32.self)))
    case (is MultiBinary, let array as MLXArray):
        return .boolTensor(
            try TensorValue(array.asArray(Int32.self).map { $0 != 0 }, shape: array.shape))
    case (is MultiDiscrete, let array as MLXArray):
        return .intTensor(
            try TensorValue(array.asArray(Int32.self).map(Int.init), shape: array.shape))
    case (let space as TextSpace, let array as MLXArray):
        let indices = array.asArray(Int32.self).prefix { $0 != -1 }.map(Int.init)
        guard indices.allSatisfy(space.charset.indices.contains) else {
            throw GymnazoError.actionOutsideSpace(envId: nil)
        }
        return .text(String(indices.map { space.charset[$0] }))
    case (let space as Dict, let values as [String: Any]):
        return .dictionary(
            try values.reduce(into: [:]) { result, entry in
                guard let space = space.spaces[entry.key] else {
                    throw GymnazoError.missingSampleKey(entry.key)
                }
                result[entry.key] = try spaceValue(from: entry.value, in: space)
            })
    case (let space as Tuple, let values as [Any]):
        return .tuple(try zip(values, space.spaces).map { try spaceValue(from: $0, in: $1) })
    case (let space as OneOf, let value as OneOfSample):
        return .tuple([
            .discrete(value.index),
            try spaceValue(from: value.value, in: space.spaces[value.index]),
        ])
    default:
        throw GymnazoError.actionOutsideSpace(envId: nil)
    }
}

extension SpaceValue {
    /// Converts a reset option of an ``Env`` for a typed environment.
    fileprivate init(resetOption value: any Sendable, key: String) throws {
        switch value {
        case let value as SpaceValue: self = value
        case let value as Bool: self = .bool(value)
        case let value as Int: self = .discrete(value)
        case let value as Double: self = .double(value)
        case let value as Float: self = .double(Double(value))
        case let value as String: self = .text(value)
        case let value as [Bool]: self = .multiBinary(value)
        case let value as [Int]: self = .multiDiscrete(value)
        case let value as [Float]: self = .continuous(value, shape: [value.count])
        case let value as [Double]: self = .continuous(value.map(Float.init), shape: [value.count])
        default:
            throw GymnazoError.invalidConfiguration(
                "The reset option \(key) must be a number, a string, a Bool, an array of these or "
                    + "a SpaceValue.")
        }
    }
}
