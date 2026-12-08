import MLX

/// A space whose samples are fixed-shape tensors, so many samples can be drawn at once.
public protocol TensorSpace: Space {
    /// Draws `count` samples stacked along a new leading axis.
    func sampleBatch(key: MLXArray, count: Int) -> MLXArray
}
