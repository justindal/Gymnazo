//
//  CompositeObservationLayout.swift
//

import MLX

/// Element offsets of each sub-space inside the flat array that ``Dict`` and ``Tuple``
/// observations use on the `Env` path.
///
/// ``Dict`` samples are the flattened sub-space values concatenated in sorted key order, and
/// ``Tuple`` samples are the flattened values concatenated in tuple order.
struct CompositeObservationLayout {
    /// Element range of each sub-space in the flat observation.
    let ranges: [Range<Int>]

    /// Total element count of the flat observation.
    var count: Int { ranges.last?.upperBound ?? 0 }

    init(_ spaces: [any Space]) throws {
        var ranges: [Range<Int>] = []
        var offset = 0
        for space in spaces {
            guard let shape = space.shape else {
                throw GymnazoError.invalidObservationSpace
            }
            let size = shape.reduce(1, *)
            ranges.append(offset..<(offset + size))
            offset += size
        }
        self.ranges = ranges
    }

    /// Sorted keys of a ``Dict`` space, in the order its samples are laid out.
    static func sortedKeys(_ space: Dict) -> [String] {
        space.spaces.keys.sorted()
    }

    /// Layout of a ``Dict`` space.
    init(dict: Dict) throws {
        try self.init(Self.sortedKeys(dict).map { dict.spaces[$0]! })
    }

    /// Returns the concatenation of the selected segments of a flat observation.
    func gather(_ observation: MLXArray, segments: [Int]) -> MLXArray {
        let flat = observation.reshaped([-1])
        let parts = segments.map { flat[ranges[$0]] }
        if parts.count == 1 { return parts[0] }
        return MLX.concatenated(parts)
    }
}
