/// Transforms shared by single-environment and vector value wrappers.
enum ValueWrapperTransforms {
    /// Validates optional reward clipping bounds.
    ///
    /// - Throws: If both bounds are supplied and minimum exceeds maximum.
    static func validateRewardBounds(min minimum: Double?, max maximum: Double?) throws {
        if let minimum, let maximum, minimum > maximum {
            throw GymnazoError.invalidConfiguration("Reward clipping bounds are reversed.")
        }
    }

    /// Clips a reward to optional bounds.
    static func clipReward(_ reward: Double, min minimum: Double?, max maximum: Double?) -> Double {
        Swift.min(Swift.max(reward, minimum ?? -.infinity), maximum ?? .infinity)
    }

    /// Returns a box with the same bounds laid out in a new shape.
    ///
    /// - Throws: If shape dimensions are invalid or change the element count.
    static func reshapedSpace(_ space: BoxValueSpace, shape: [Int]) throws -> BoxValueSpace {
        let count = try TensorValue<Float>.elementCount(for: shape)
        guard count == space.low.count else {
            throw GymnazoError.invalidConfiguration(
                "Reshaped observations must preserve the element count."
            )
        }
        return try BoxValueSpace(
            low: TensorValue(space.low.elements, shape: shape),
            high: TensorValue(space.high.elements, shape: shape)
        )
    }

    /// Reshapes a tensor without changing its elements.
    static func reshape(_ value: TensorValue<Float>, to shape: [Int]) throws -> TensorValue<Float> {
        try TensorValue(value.elements, shape: shape)
    }

    /// Returns a dictionary space restricted to the selected keys.
    ///
    /// - Throws: If keys are duplicated or unknown.
    static func filteredSpace(
        _ space: DictionaryValueSpace,
        keys: [String]
    ) throws -> DictionaryValueSpace {
        guard Set(keys).count == keys.count else {
            throw GymnazoError.invalidConfiguration("Filter keys must be unique.")
        }
        var spaces: [String: AnyValueSpace] = [:]
        for key in keys {
            guard let element = space.spaces[key] else {
                throw GymnazoError.invalidConfiguration("Unknown dictionary filter key: \(key).")
            }
            spaces[key] = element
        }
        return DictionaryValueSpace(spaces)
    }

    /// Keeps the selected keys of a dictionary observation.
    static func filter(
        _ observation: [String: SpaceValue],
        keys: [String]
    ) -> [String: SpaceValue] {
        Dictionary(
            uniqueKeysWithValues: keys.compactMap { key in
                observation[key].map { (key, $0) }
            })
    }

    /// Returns a tuple space restricted to the selected indices.
    ///
    /// - Throws: If indices are duplicated or outside the tuple space.
    static func filteredSpace(
        _ space: TupleValueSpace,
        indices: [Int]
    ) throws -> TupleValueSpace {
        guard Set(indices).count == indices.count,
            indices.allSatisfy(space.spaces.indices.contains)
        else {
            throw GymnazoError.invalidConfiguration("Tuple filter indices are invalid.")
        }
        return TupleValueSpace(indices.map { space.spaces[$0] })
    }

    /// Keeps the selected indices of a tuple observation.
    static func filter(_ observation: [SpaceValue], indices: [Int]) -> [SpaceValue] {
        indices.map { observation[$0] }
    }
}
