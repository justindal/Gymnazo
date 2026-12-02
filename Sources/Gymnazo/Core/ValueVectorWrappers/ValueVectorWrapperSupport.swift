import Foundation

/// Helpers shared by the typed vector wrappers.
enum ValueVectorWrapperSupport {
    /// Returns the box behind an erased space, or throws for other spaces.
    static func box(
        _ space: AnyValueSpace,
        operation: String
    ) throws -> BoxValueSpace {
        guard let box = space.typedSpace(as: BoxValueSpace.self) else {
            throw GymnazoError.unsupportedSpaceOperation(
                operation: operation,
                spaceType: space.erasedTypeName
            )
        }
        return box
    }

    /// Returns a box with finite bounds, or throws.
    static func finiteBox(
        _ space: AnyValueSpace,
        operation: String
    ) throws -> BoxValueSpace {
        let box = try box(space, operation: operation)
        guard (box.low.elements + box.high.elements).allSatisfy(\.isFinite) else {
            throw GymnazoError.invalidConfiguration(
                "\(operation) requires a box space with finite bounds."
            )
        }
        return box
    }

    /// Returns an unbounded box with the supplied shape.
    static func unboundedBox(shape: [Int]) throws -> BoxValueSpace {
        try BoxValueSpace(low: -.infinity, high: .infinity, shape: shape)
    }

    /// Decodes a float tensor value from a box, or throws.
    static func tensor(
        _ value: SpaceValue,
        in space: BoxValueSpace,
        role: String
    ) throws -> TensorValue<Float> {
        guard let tensor = space.decodeValue(value), tensor.shape == space.shape else {
            throw GymnazoError.invalidState("A vector \(role) is not a tensor of shape \(space.shape).")
        }
        return tensor
    }

    /// Validates scalar rescale bounds.
    static func validateRescaleBounds(min minimum: Float, max maximum: Float) throws {
        guard minimum.isFinite, maximum.isFinite, minimum < maximum else {
            throw GymnazoError.invalidConfiguration(
                "Rescale bounds must be finite with minimum below maximum."
            )
        }
    }

    /// Maps each element linearly from one range to another, clamped to the target.
    static func rescale(
        _ value: TensorValue<Float>,
        fromLow: [Float],
        fromHigh: [Float],
        toLow: [Float],
        toHigh: [Float]
    ) throws -> TensorValue<Float> {
        var elements: [Float] = []
        elements.reserveCapacity(value.count)
        for index in value.elements.indices {
            let sourceRange = fromHigh[index] - fromLow[index]
            let targetLow = toLow[index]
            let targetHigh = toHigh[index]
            let fraction = sourceRange > 0 ? (value.elements[index] - fromLow[index]) / sourceRange : 0
            let mapped = targetLow + (targetHigh - targetLow) * fraction
            elements.append(Swift.min(Swift.max(mapped, targetLow), targetHigh))
        }
        return try TensorValue(elements, shape: value.shape)
    }

    /// Returns the flattened lower and upper bounds of a fixed-size space.
    ///
    /// Unknown subspaces are unbounded.
    static func flatBounds(_ space: AnyValueSpace) -> (low: [Float], high: [Float])? {
        guard let dimension = space.flatDimension else { return nil }
        if let box = space.typedSpace(as: BoxValueSpace.self) {
            return (box.low.elements, box.high.elements)
        }
        if space.typedSpace(as: DiscreteValueSpace.self) != nil
            || space.typedSpace(as: MultiBinaryValueSpace.self) != nil
            || space.typedSpace(as: MultiDiscreteValueSpace.self) != nil
        {
            return (
                [Float](repeating: 0, count: dimension),
                [Float](repeating: 1, count: dimension)
            )
        }
        var children: [AnyValueSpace]?
        if let dictionary = space.typedSpace(as: DictionaryValueSpace.self) {
            children = dictionary.spaces.keys.sorted().compactMap { dictionary.spaces[$0] }
        } else if let tuple = space.typedSpace(as: TupleValueSpace.self) {
            children = tuple.spaces
        }
        if let children {
            var low: [Float] = []
            var high: [Float] = []
            for child in children {
                guard let bounds = flatBounds(child) else { return nil }
                low += bounds.low
                high += bounds.high
            }
            if low.count == dimension { return (low, high) }
        }
        return (
            [Float](repeating: -.infinity, count: dimension),
            [Float](repeating: .infinity, count: dimension)
        )
    }

    /// Returns whether a slot's entry in this step is a next-step autoreset.
    ///
    /// Such entries carry a reset observation and a zero reward, and are not
    /// part of either episode.
    static func isAutoresetEntry(_ result: ValueVectorStep<SpaceValue>, at index: Int) -> Bool {
        result.resetInfos[index] != nil
            && !result.terminations[index]
            && !result.truncations[index]
    }

    /// Returns whether a slot finished its episode in this step.
    static func isDone(_ result: ValueVectorStep<SpaceValue>, at index: Int) -> Bool {
        result.terminations[index] || result.truncations[index]
    }

    /// Returns a step with observations and terminal observations replaced.
    static func replacingObservations(
        _ result: ValueVectorStep<SpaceValue>,
        _ transform: (SpaceValue) throws -> SpaceValue
    ) throws -> ValueVectorStep<SpaceValue> {
        ValueVectorStep(
            observations: try result.observations.map(transform),
            rewards: result.rewards,
            terminations: result.terminations,
            truncations: result.truncations,
            infos: result.infos,
            finalObservations: try result.finalObservations.map { try $0.map(transform) },
            finalInfos: result.finalInfos,
            resetInfos: result.resetInfos
        )
    }
}

/// Rejects overlapping operations on a stateful vector wrapper.
struct ValueVectorWrapperGate {
    private var isPerforming = false

    mutating func begin() throws {
        guard !isPerforming else {
            throw GymnazoError.invalidState("A vector wrapper operation is already active.")
        }
        isPerforming = true
    }

    mutating func end() {
        isPerforming = false
    }
}
