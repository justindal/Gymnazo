import MLX
import MLXNN

/// Categorical distribution for discrete action spaces.
///
/// Used when the action space is a finite set of discrete choices.
/// The distribution is parameterized by logits (unnormalized log probabilities).
final class CategoricalDistribution: Distribution, DistributionWithNet {
    private let actionDim: Int
    private var logits: MLXArray
    private var probs: MLXArray

    /// Creates a CategoricalDistribution.
    ///
    /// - Parameter actionDim: Number of discrete actions.
    init(actionDim: Int) {
        self.actionDim = actionDim
        self.logits = MLXArray([])
        self.probs = MLXArray([])
    }

    /// Creates the network for producing action logits.
    ///
    /// - Parameters:
    ///   - latentDim: Dimension of the latent features.
    ///   - logStdInit: Unused for categorical (required by protocol).
    /// - Returns: Action network and nil (no log_std for categorical).
    static func probaDistributionNet(
        latentDim: Int,
        logStdInit: Float = 0.0
    ) -> (any UnaryLayer, MLXArray?) {
        fatalError("Use probaDistributionNet(latentDim:actionDim:) instead.")
    }

    /// Creates the network for this distribution with the correct action dim.
    ///
    /// - Parameters:
    ///   - latentDim: Dimension of the latent features.
    ///   - actionDim: Number of discrete actions.
    /// - Returns: Action network.
    static func probaDistributionNet(
        latentDim: Int,
        actionDim: Int
    ) -> Linear {
        return Linear(latentDim, actionDim)
    }

    /// Sets the distribution parameters from logits.
    ///
    /// - Parameters:
    ///   - actionLogits: Unnormalized log probabilities.
    ///   - actionMask: Which actions are allowed, or `nil` for all of them. The others get a
    ///     probability of 0.
    /// - Returns: Self for chaining.
    @discardableResult
    func probaDistribution(actionLogits: MLXArray, actionMask: MLXArray? = nil) -> Self {
        // Minus infinity would make the entropy NaN.
        self.logits = actionMask.map { MLX.which($0, actionLogits, Float(-1e8)) } ?? actionLogits
        self.probs = MLX.softmax(logits, axis: -1)
        return self
    }

    func logProb(_ actions: MLXArray) -> MLXArray {
        let logProbs = logSoftmax(logits, axis: -1)
        let actionIndices = actions.asType(.int32)
        return MLX.takeAlong(logProbs, actionIndices.expandedDimensions(axis: -1), axis: -1)
            .squeezed(axis: -1)
    }

    func entropy() -> MLXArray? {
        let logProbs = logSoftmax(logits, axis: -1)
        let entropy = -MLX.sum(probs * logProbs, axis: -1)
        return entropy
    }

    func sample(key: MLXArray? = nil) -> MLXArray {
        if let key = key {
            return MLX.categorical(logits, axis: -1, key: key)
        }
        return MLX.categorical(logits, axis: -1)
    }

    func mode() -> MLXArray {
        return MLX.argMax(logits, axis: -1)
    }
}

private func logSoftmax(_ x: MLXArray, axis: Int) -> MLXArray {
    let m = MLX.max(x, axis: axis)
    let mExp = m.expandedDimensions(axis: axis)
    let shifted = x - mExp
    let logZ = MLX.log(MLX.sum(MLX.exp(shifted), axis: axis)) + m
    return x - logZ.expandedDimensions(axis: axis)
}

/// Multi-categorical distribution for multi-discrete action spaces.
///
/// Used when the action space consists of multiple independent discrete choices.
final class MultiCategoricalDistribution: Distribution {
    private let actionDims: [Int]
    private var distributions: [CategoricalDistribution]

    /// Creates a MultiCategoricalDistribution.
    ///
    /// - Parameter actionDims: Array of sizes for each discrete dimension.
    init(actionDims: [Int]) {
        self.actionDims = actionDims
        self.distributions = actionDims.map { CategoricalDistribution(actionDim: $0) }
    }

    /// Creates the network for producing all action logits.
    ///
    /// - Parameters:
    ///   - latentDim: Dimension of the latent features.
    ///   - actionDims: Array of sizes for each discrete dimension.
    /// - Returns: Action network producing concatenated logits.
    static func probaDistributionNet(
        latentDim: Int,
        actionDims: [Int]
    ) -> Linear {
        let totalDim = actionDims.reduce(0, +)
        return Linear(latentDim, totalDim)
    }

    /// Sets the distribution parameters from concatenated logits.
    ///
    /// - Parameter actionLogits: Flattened logits for all dimensions.
    /// - Returns: Self for chaining.
    @discardableResult
    func probaDistribution(actionLogits: MLXArray) -> Self {
        var offset = 0
        for (i, dim) in actionDims.enumerated() {
            let sliceLogits = actionLogits[.ellipsis, offset..<(offset + dim)]
            distributions[i].probaDistribution(actionLogits: sliceLogits)
            offset += dim
        }
        return self
    }

    func logProb(_ actions: MLXArray) -> MLXArray {
        var totalLogProb = MLXArray(0.0)
        for (i, dist) in distributions.enumerated() {
            let action = actions[.ellipsis, i]
            totalLogProb = totalLogProb + dist.logProb(action)
        }
        return totalLogProb
    }

    func entropy() -> MLXArray? {
        var totalEntropy = MLXArray(0.0)
        for dist in distributions {
            if let e = dist.entropy() {
                totalEntropy = totalEntropy + e
            }
        }
        return totalEntropy
    }

    func sample(key: MLXArray? = nil) -> MLXArray {
        if let key = key {
            var currentKey = key
            var samples: [MLXArray] = []
            for dist in distributions {
                let (sampleKey, nextKey) = MLX.split(key: currentKey)
                currentKey = nextKey
                samples.append(dist.sample(key: sampleKey))
            }
            return MLX.stacked(samples, axis: -1)
        }
        return MLX.stacked(distributions.map { $0.sample() }, axis: -1)
    }

    func mode() -> MLXArray {
        let modes = distributions.map { $0.mode() }
        return MLX.stacked(modes, axis: -1)
    }
}
