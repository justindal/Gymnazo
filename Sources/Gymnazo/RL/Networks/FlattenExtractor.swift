import MLX
import MLXNN

/// A space whose samples can be flattened to a vector.
public protocol FlattenableSpace {
    var shape: [Int]? { get }
}

/// Flattens the input, used as a placeholder when feature extraction is not needed.
public class FlattenExtractor: Module, UnaryLayer, FeaturesExtractor {
    public let featuresDim: Int

    /// Creates an extractor that outputs `featuresDim` features.
    public init(featuresDim: Int) {
        precondition(featuresDim > 0)
        self.featuresDim = featuresDim
        super.init()
    }

    /// Creates an extractor whose output size is the number of elements in `observationSpace`.
    public convenience init<S: FlattenableSpace>(_ observationSpace: S) {
        guard let shape = observationSpace.shape, !shape.isEmpty else {
            preconditionFailure("")
        }
        let dim = shape.reduce(1, *)
        precondition(dim > 0)
        self.init(featuresDim: dim)
    }

    /// Flattens `x` to `[batch, features]`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shape = x.shape

        if shape.count <= 1 {
            return x.reshaped([1, shape.reduce(1, *)])
        }

        if shape.count == 2 {
            return x
        }

        let batch = shape[0]
        let rest = shape.dropFirst().reduce(1, *)
        return x.reshaped([batch, rest])
    }

}
