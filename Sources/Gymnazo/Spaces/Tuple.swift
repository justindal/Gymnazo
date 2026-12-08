import Foundation
import MLX

/// A space representing a tuple of multiple sub-spaces.
/// Samples are concatenated MLXArrays from each sub-space.
public struct Tuple: Space {
    /// The sub-spaces, in order.
    public let spaces: [any Space]

    /// Creates a tuple space from ordered sub-spaces.
    public init(_ spaces: [any Space]) {
        self.spaces = spaces
    }

    /// Creates a tuple space from ordered sub-spaces.
    public init(_ spaces: any Space...) {
        self.spaces = spaces
    }

    public var shape: [Int]? {
        nil
    }

    public var dtype: DType? {
        nil
    }

    /// Samples from each sub-space and concatenates the results.
    public func sample(key: MLXArray, mask: MLXArray?, probability: MLXArray?) -> MLXArray {
        precondition(
            mask == nil && probability == nil,
            "Tuple masks require the typed tuple API"
        )
        guard !spaces.isEmpty else {
            return MLXArray([Float]())
        }
        let keys = MLX.split(key: key, into: spaces.count)
        var samples: [MLXArray] = []

        for (i, space) in spaces.enumerated() {
            let s = space.sample(key: keys[i], mask: nil, probability: nil)
            samples.append(s.flattened())
        }

        return MLX.concatenated(samples)
    }

    /// Returns `true` if the concatenated array can be split into valid sub-space samples.
    public func contains(_ x: MLXArray) -> Bool {
        packedContains(x, spaces: spaces)
    }

    /// The sub-space at `index`.
    public subscript(index: Int) -> any Space {
        return spaces[index]
    }
}
