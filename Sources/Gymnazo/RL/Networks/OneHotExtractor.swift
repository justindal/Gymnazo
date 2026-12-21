import MLX
import MLXNN

/// Encodes `Discrete` and `MultiDiscrete` observations as one-hot features.
///
/// Category numbers carry no order, so a network should not see them as magnitudes. Each
/// component becomes one segment with a feature per category, as in Stable-Baselines3.
final class OneHotExtractor: Module, UnaryLayer, FeaturesExtractor {
    let featuresDim: Int
    private let counts: [Int]
    private let starts: [Int]

    /// Creates the extractor.
    ///
    /// - Parameters:
    ///   - counts: The number of categories in each component.
    ///   - starts: The smallest category in each component.
    init(counts: [Int], starts: [Int]) {
        precondition(!counts.isEmpty && counts.count == starts.count)
        self.counts = counts
        self.starts = starts
        self.featuresDim = counts.reduce(0, +)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let values = x.reshaped([-1, counts.count]).asType(.int32)
        let segments = counts.indices.map { index in
            let first = Int32(starts[index])
            let categories = MLXArray(first..<(first + Int32(counts[index])))
            return values[0..., index..<(index + 1)] .== categories
        }
        return concatenated(segments, axis: 1).asType(.float32)
    }
}
