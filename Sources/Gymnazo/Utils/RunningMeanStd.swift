import Foundation
import MLX

/// Computes running mean and variance using Welford's online algorithm.
///
/// This is useful for normalizing observations or rewards during training.
///
public final class RunningMeanStd<T: FloatingPoint> {
    /// The running mean.
    public private(set) var mean: T
    /// The sum of squared differences from the mean.
    public private(set) var varSum: T
    /// The number of values seen.
    public private(set) var count: T

    /// Creates empty statistics.
    public init() {
        self.mean = T.zero
        self.varSum = T.zero
        self.count = T.zero
    }

    /// Updates the running statistics with a new value.
    public func update(_ x: T) {
        count += 1
        let delta = x - mean
        mean = mean + delta / count
        let delta2 = x - mean
        varSum = varSum + delta * delta2
    }

    /// The unbiased sample variance.
    public var variance: T {
        if count < 2 { return T(1) }
        return varSum / (count - 1)
    }

    /// Resets the statistics.
    public func reset() {
        mean = T.zero
        varSum = T.zero
        count = T.zero
    }
}

/// Computes running mean and variance for MLXArrays using Welford's algorithm.
public final class RunningMeanStdMLX {
    /// The running mean of each element.
    public private(set) var mean: MLXArray
    /// The sum of squared differences from the mean, per element.
    public private(set) var varSum: MLXArray
    /// The number of values seen.
    public private(set) var count: Float

    /// Creates empty statistics for arrays of the given shape.
    public init(shape: [Int]) {
        self.mean = MLX.zeros(shape)
        self.varSum = MLX.zeros(shape)
        self.count = 0
    }

    /// Updates the running statistics with a new observation.
    public func update(_ x: MLXArray) {
        count += 1
        let delta = x - mean
        mean = mean + delta / count
        let delta2 = x - mean
        varSum = varSum + delta * delta2
    }

    /// Updates the running statistics with a batch of observations stacked on axis 0.
    ///
    /// Merges the batch moments with Chan's parallel algorithm, so the result equals calling
    /// ``update(_:)`` once per row.
    ///
    /// - Parameter batch: Observations with shape `[batchCount] + mean.shape`.
    public func update(batch: MLXArray) {
        let batchCount = batch.dim(0)
        guard batchCount > 0 else { return }
        let values = batch.asType(.float32)
        let n = Float(batchCount)
        let batchMean = values.mean(axis: 0)
        let centered = values - batchMean
        let batchVarSum = (centered * centered).sum(axis: 0)

        let total = count + n
        let delta = batchMean - mean
        mean = mean + delta * (n / total)
        varSum = varSum + batchVarSum + delta * delta * (count * n / total)
        count = total
    }

    /// The unbiased sample variance.
    public var variance: MLXArray {
        if count < 2 { return MLX.ones(mean.shape) }
        return varSum / (count - 1)
    }

    /// The standard deviation.
    public var std: MLXArray {
        MLX.sqrt(variance)
    }

    /// Resets the statistics.
    public func reset() {
        mean = MLX.zeros(mean.shape)
        varSum = MLX.zeros(mean.shape)
        count = 0
    }
}
