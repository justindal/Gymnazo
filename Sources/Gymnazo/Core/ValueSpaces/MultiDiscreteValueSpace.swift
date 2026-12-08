/// A typed tensor of independent integer ranges with optional starts.
public struct MultiDiscreteValueSpace: ValueBatchingSpace {
    /// The number of values of each element.
    public let nvec: TensorValue<Int>
    /// The smallest value of each element.
    public let start: TensorValue<Int>

    /// Creates a multi-discrete space from range sizes and optional starts.
    ///
    /// - Parameters:
    ///   - nvec: Number of values in each component range.
    ///   - start: Optional first value for each component.
    /// - Throws: If shapes, ranges, or starts are invalid.
    public init(nvec: TensorValue<Int>, start: TensorValue<Int>? = nil) throws {
        let start =
            try start ?? TensorValue([Int](repeating: 0, count: nvec.count), shape: nvec.shape)
        guard nvec.shape == start.shape else {
            throw GymnazoError.invalidConfiguration("MultiDiscrete bounds must have equal shapes.")
        }
        guard nvec.elements.allSatisfy({ $0 > 0 }) else {
            throw GymnazoError.invalidConfiguration("MultiDiscrete counts must be positive.")
        }
        for (offset, count) in zip(start.elements, nvec.elements) {
            guard !offset.addingReportingOverflow(count).overflow else {
                throw GymnazoError.invalidConfiguration("MultiDiscrete bounds overflow Int.")
            }
        }
        self.nvec = nvec
        self.start = start
    }

    /// Creates a one-dimensional multi-discrete space.
    ///
    /// - Parameters:
    ///   - nvec: Number of values in each component range.
    ///   - start: Optional first value for each component.
    /// - Throws: If ranges or starts are invalid.
    public init(_ nvec: [Int], start: [Int]? = nil) throws {
        let counts = try TensorValue(nvec, shape: [nvec.count])
        let offsets = try start.map { try TensorValue($0, shape: [nvec.count]) }
        try self.init(nvec: counts, start: offsets)
    }

    public var shape: [Int] {
        nvec.shape
    }

    /// Returns whether all integer components are within their ranges.
    ///
    /// - Parameter value: The tensor to validate.
    /// - Returns: True when every component is in range.
    public func containsValue(_ value: TensorValue<Int>) -> Bool {
        guard value.shape == shape else { return false }
        return zip(zip(value.elements, start.elements), nvec.elements).allSatisfy { pair, count in
            let (element, offset) = pair
            let upper = offset.addingReportingOverflow(count)
            return !upper.overflow && element >= offset && element < upper.partialValue
        }
    }

    /// Samples one integer from each component range.
    ///
    /// - Parameter generator: The random generator used for sampling.
    /// - Returns: A sampled multi-discrete tensor.
    /// - Throws: If the space configuration cannot be sampled.
    public func sample(using generator: inout SeededGenerator) throws
        -> TensorValue<Int>
    {
        let values = try zip(start.elements, nvec.elements).map { offset, count in
            let upper = offset.addingReportingOverflow(count)
            guard !upper.overflow else {
                throw GymnazoError.invalidConfiguration("MultiDiscrete bounds overflow Int.")
            }
            return Int.random(in: offset..<upper.partialValue, using: &generator)
        }
        return try TensorValue(values, shape: shape)
    }
}
