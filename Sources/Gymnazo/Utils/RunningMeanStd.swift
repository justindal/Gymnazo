import Foundation
import MLX

/// A snapshot of the running statistics behind a normalization wrapper.
///
/// Read it from one wrapper and pass it to another wrapper's `setStatistics(_:)` to normalize both
/// the same way, or encode it to keep the statistics between launches.
public struct NormalizationStatistics: Codable, Equatable, Sendable {
    /// The running mean of each element.
    public var mean: [Double]
    /// The sum of squared deviations from the mean, for each element.
    public var varSum: [Double]
    /// The number of values the statistics cover.
    public var count: Double

    public init(mean: [Double], varSum: [Double], count: Double) {
        self.mean = mean
        self.varSum = varSum
        self.count = count
    }

    func validate(elementCount: Int) throws {
        guard mean.count == elementCount, varSum.count == elementCount else {
            throw GymnazoError.invalidConfiguration(
                "Normalization statistics hold \(mean.count) elements, expected \(elementCount)."
            )
        }
        guard count >= 0 else {
            throw GymnazoError.invalidConfiguration(
                "Normalization statistics need a non-negative count, got \(count)."
            )
        }
    }
}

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

    func restore(mean: T, varSum: T, count: T) {
        self.mean = mean
        self.varSum = varSum
        self.count = count
    }
}

extension RunningMeanStd where T == Double {
    /// A snapshot of the running statistics.
    public var statistics: NormalizationStatistics {
        NormalizationStatistics(mean: [mean], varSum: [varSum], count: count)
    }

    /// Replaces the running statistics.
    ///
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the snapshot does not hold one element.
    public func setStatistics(_ statistics: NormalizationStatistics) throws {
        try statistics.validate(elementCount: 1)
        restore(
            mean: statistics.mean[0], varSum: statistics.varSum[0], count: statistics.count)
    }
}

/// Computes running mean and variance for MLXArrays using Welford's algorithm.
public final class RunningMeanStdMLX {
    /// The running mean of each element.
    public private(set) var mean: MLXArray
    /// The sum of squared differences from the mean, per element.
    public private(set) var varSum: MLXArray
    /// The number of values seen. A `Float` would stop counting at 2^24.
    public private(set) var count: Double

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
        mean = mean + delta / Float(count)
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
        let n = Double(batchCount)
        let batchMean = values.mean(axis: 0)
        let centered = values - batchMean
        let batchVarSum = (centered * centered).sum(axis: 0)

        let total = count + n
        let delta = batchMean - mean
        mean = mean + delta * Float(n / total)
        varSum = varSum + batchVarSum + delta * delta * Float(count * n / total)
        count = total
    }

    /// The unbiased sample variance.
    public var variance: MLXArray {
        if count < 2 { return MLX.ones(mean.shape) }
        return varSum / Float(count - 1)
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

    /// A snapshot of the running statistics, with elements in row-major order.
    public var statistics: NormalizationStatistics {
        NormalizationStatistics(
            mean: mean.asType(.float32).asArray(Float.self).map(Double.init),
            varSum: varSum.asType(.float32).asArray(Float.self).map(Double.init),
            count: count
        )
    }

    /// Replaces the running statistics.
    ///
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the element count differs.
    public func setStatistics(_ statistics: NormalizationStatistics) throws {
        try statistics.validate(elementCount: mean.size)
        let shape = mean.shape
        mean = MLXArray(statistics.mean.map(Float.init), shape)
        varSum = MLXArray(statistics.varSum.map(Float.init), shape)
        count = statistics.count
    }
}
