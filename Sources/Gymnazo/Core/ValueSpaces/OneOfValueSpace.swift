/// A value from a ``OneOfValueSpace``: the chosen sub-space index and its value.
public struct OneOfValue: Sendable, Equatable {
    /// The index of the chosen sub-space.
    public let index: Int
    /// The value from the chosen sub-space.
    public let value: SpaceValue

    /// Creates a one-of value.
    ///
    /// - Parameters:
    ///   - index: The index of the chosen sub-space.
    ///   - value: The value from that sub-space.
    public init(index: Int, value: SpaceValue) {
        self.index = index
        self.value = value
    }
}

/// A typed space whose values come from exactly one of several sub-spaces.
///
/// Erased values use Gymnasium's tuple form, `.tuple([.discrete(index), value])`.
public struct OneOfValueSpace: ValueBatchingSpace, SpaceValueConvertible {
    /// The sub-spaces, in order.
    public let spaces: [AnyValueSpace]

    /// Creates a one-of space from ordered erased sub-spaces.
    ///
    /// - Parameter spaces: The sub-spaces in index order.
    /// - Throws: If `spaces` is empty.
    public init(_ spaces: [AnyValueSpace]) throws {
        guard !spaces.isEmpty else {
            throw GymnazoError.invalidConfiguration("OneOf spaces require at least one sub-space.")
        }
        self.spaces = spaces
    }

    /// Returns whether the index names a sub-space and the value belongs to it.
    ///
    /// - Parameter value: The value to validate.
    /// - Returns: `true` when the value belongs to the space.
    public func containsValue(_ value: OneOfValue) -> Bool {
        spaces.indices.contains(value.index) && spaces[value.index].containsValue(value.value)
    }

    /// Picks a sub-space uniformly and samples from it.
    ///
    /// - Parameter generator: The random generator used for sampling.
    /// - Returns: A sampled one-of value.
    /// - Throws: If the chosen sub-space cannot sample.
    public func sample(using generator: inout SeededGenerator) throws -> OneOfValue {
        let index = Int.random(in: spaces.indices, using: &generator)
        return OneOfValue(index: index, value: try spaces[index].sample(using: &generator))
    }

    /// Erases a one-of value as an `(index, value)` tuple.
    ///
    /// - Parameter value: The value to encode.
    /// - Returns: The tuple representation.
    public func encodeValue(_ value: OneOfValue) -> SpaceValue {
        .tuple([.discrete(value.index), value.value])
    }

    /// Decodes an `(index, value)` tuple.
    ///
    /// - Parameter value: The erased value to decode.
    /// - Returns: The one-of value, or nil for another shape.
    public func decodeValue(_ value: SpaceValue) -> OneOfValue? {
        guard case .tuple(let parts) = value, parts.count == 2,
            case .discrete(let index) = parts[0]
        else { return nil }
        return OneOfValue(index: index, value: parts[1])
    }
}

extension OneOfValueSpace: ValueFlatteningSpace {
    /// One index slot plus the largest sub-space dimension, when every sub-space has one.
    public var flatDimension: Int? {
        let dimensions = spaces.compactMap(\.flatDimension)
        guard dimensions.count == spaces.count, let widest = dimensions.max() else { return nil }
        return 1 + widest
    }

    /// Flattens as `[index, value..., zeroPadding...]`, or as an `(index, value)` tuple
    /// when a sub-space has no fixed dimension.
    ///
    /// - Parameter value: The value to flatten.
    /// - Returns: The flattened representation.
    /// - Throws: If the value is outside the space.
    public func flattenValue(_ value: OneOfValue) throws -> FlattenedValue {
        guard containsValue(value) else {
            throw GymnazoError.invalidState("Cannot flatten a value outside the one-of space.")
        }
        let inner = try spaces[value.index].flattenValue(value.value)
        guard let flatDimension else {
            return .tuple([.vector([Float(value.index)]), inner])
        }
        guard case .vector(let elements) = inner else {
            throw GymnazoError.invalidState("A fixed one-of subspace did not flatten to a vector.")
        }
        let padding = [Float](repeating: 0, count: flatDimension - 1 - elements.count)
        return .vector([Float(value.index)] + elements + padding)
    }

    /// Restores a value from its flattened representation.
    ///
    /// - Parameter value: The flattened representation.
    /// - Returns: The restored value.
    /// - Throws: If the representation is invalid for the space.
    public func unflattenValue(_ value: FlattenedValue) throws -> OneOfValue {
        let index: Int
        let inner: FlattenedValue
        switch value {
        case .vector(let elements) where flatDimension != nil && elements.count == flatDimension:
            index = try Self.index(elements[0], count: spaces.count)
            guard let dimension = spaces[index].flatDimension else {
                throw GymnazoError.invalidState("A one-of subspace lost its flat dimension.")
            }
            inner = .vector(Array(elements[1..<(1 + dimension)]))
        case .tuple(let parts) where flatDimension == nil && parts.count == 2:
            guard case .vector(let indexVector) = parts[0], indexVector.count == 1 else {
                throw GymnazoError.invalidState("The flattened one-of index is invalid.")
            }
            index = try Self.index(indexVector[0], count: spaces.count)
            inner = parts[1]
        default:
            throw GymnazoError.invalidState("The flattened one-of value has an invalid shape.")
        }
        let result = OneOfValue(index: index, value: try spaces[index].unflattenValue(inner))
        guard containsValue(result) else {
            throw GymnazoError.invalidState("The unflattened one-of value is outside the space.")
        }
        return result
    }

    private static func index(_ value: Float, count: Int) throws -> Int {
        guard value.rounded() == value, value >= 0, value < Float(count) else {
            throw GymnazoError.invalidState("The flattened one-of index is out of range.")
        }
        return Int(value)
    }
}
