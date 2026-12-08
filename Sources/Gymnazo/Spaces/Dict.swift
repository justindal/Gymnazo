import Foundation
import MLX

/// A space representing a dictionary of named sub-spaces.
/// Samples are concatenated MLXArrays from each sub-space (sorted by key).
public struct Dict: Space {
    /// The sub-spaces, by key.
    public let spaces: [String: any Space]

    /// Creates a dictionary space from keyed sub-spaces.
    public init(_ spaces: [String: any Space]) {
        self.spaces = spaces
    }

    public var shape: [Int]? {
        nil
    }

    public var dtype: DType? {
        nil
    }

    /// Samples from each sub-space and concatenates the results (sorted by key).
    public func sample(key: MLXArray, mask: MLXArray?, probability: MLXArray?) -> MLXArray {
        precondition(
            mask == nil && probability == nil,
            "Dictionary masks require the typed dictionary API"
        )
        let sortedKeys = spaces.keys.sorted()
        guard !sortedKeys.isEmpty else {
            return MLXArray([Float]())
        }
        let keys = MLX.split(key: key, into: sortedKeys.count)
        var samples: [MLXArray] = []

        for (i, k) in sortedKeys.enumerated() {
            let space = spaces[k]!
            let s = space.sample(key: keys[i], mask: nil, probability: nil)
            samples.append(s.flattened())
        }

        return MLX.concatenated(samples)
    }

    /// Returns `true` if the concatenated array can be split into valid sub-space samples.
    public func contains(_ x: MLXArray) -> Bool {
        packedContains(x, spaces: spaces.keys.sorted().map { spaces[$0]! })
    }

    /// The sub-space for `key`, or `nil`.
    public subscript(key: String) -> (any Space)? {
        return spaces[key]
    }
}
