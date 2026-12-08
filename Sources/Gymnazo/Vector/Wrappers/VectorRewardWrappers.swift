import Foundation
import MLX

extension VectorWrappers {
    /// Transforms rewards with a closure, either on the `[numEnvs]` batch or per sub-environment.
    ///
    /// The per-slot form mirrors Gymnasium's `VectorizeTransformReward` and takes the same
    /// `(Double) -> Double` closure as the single-environment `TransformReward`.
    @MainActor
    open class TransformReward: VectorRewardWrapper {
        private let batchTransform: (MLXArray) throws -> MLXArray

        /// Creates the wrapper from a closure applied to the `[numEnvs]` reward batch.
        public init(env: any VectorEnv, transform: @escaping (MLXArray) throws -> MLXArray) {
            self.batchTransform = transform
            super.init(env: env)
        }

        /// Creates the wrapper from a closure applied to each sub-environment's reward.
        public init(env: any VectorEnv, singleTransform: @escaping (Double) throws -> Double) {
            self.batchTransform = { rewards in
                let values = try rewards.asType(.float32).asArray(Float.self).map {
                    Float(try singleTransform(Double($0)))
                }
                return MLXArray(values)
            }
            super.init(env: env)
        }

        open override func rewards(_ rewards: MLXArray) throws -> MLXArray {
            try batchTransform(rewards)
        }
    }

    /// Clips rewards to `[minReward, maxReward]`. Either bound may be omitted, but not both.
    ///
    /// Mirrors Gymnasium's vector `ClipReward`.
    @MainActor
    public final class ClipReward: TransformReward {
        /// The lower bound, or `nil` for none.
        public let minReward: Float?
        /// The upper bound, or `nil` for none.
        public let maxReward: Float?

        /// Wraps `env`, clipping rewards to `[minReward, maxReward]`.
        ///
        /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` when both bounds are `nil` or `minReward > maxReward`.
        public init(env: any VectorEnv, minReward: Float? = nil, maxReward: Float? = nil) throws {
            guard minReward != nil || maxReward != nil else {
                throw GymnazoError.invalidConfiguration(
                    "ClipReward: at least one of minReward and maxReward must be set"
                )
            }
            if let minReward, let maxReward, minReward > maxReward {
                throw GymnazoError.invalidConfiguration(
                    "ClipReward: minReward must be <= maxReward"
                )
            }
            self.minReward = minReward
            self.maxReward = maxReward
            super.init(env: env, transform: { rewards in
                var clipped = rewards
                if let minReward { clipped = MLX.maximum(clipped, MLXArray(minReward)) }
                if let maxReward { clipped = MLX.minimum(clipped, MLXArray(maxReward)) }
                return clipped
            })
        }
    }

    /// Scales rewards so their discounted return has roughly unit variance.
    ///
    /// Each sub-environment keeps its own discounted return `G = gamma * G + reward`, which is
    /// zeroed once the episode terminates or truncates. The returns of every slot feed one shared
    /// running variance, and rewards are divided by `sqrt(variance + epsilon)`, like the
    /// single-environment `NormalizeReward`.
    ///
    /// Under ``AutoresetMode/nextStep`` the reset-only step that follows an episode end doesn't
    /// update the statistics.
    @MainActor
    public final class NormalizeReward: VectorWrapper {
        public let env: any VectorEnv
        /// The discount factor of the tracked return.
        public let gamma: Float
        /// Added to the standard deviation to avoid division by zero.
        public let epsilon: Float

        /// Whether new returns update the running statistics. Set to `false` for evaluation.
        public var updateRunningMean: Bool = true

        /// The running statistics of the per-slot discounted returns.
        public let runningMeanStd = RunningMeanStdMLX(shape: [])

        /// The current per-slot discounted returns.
        public private(set) var accumulatedReturns: [Float]

        private var previousDones: [Bool]

        /// Wraps `env`, normalizing its rewards.
        public init(env: any VectorEnv, gamma: Float = 0.99, epsilon: Float = 1e-8) {
            self.env = env
            self.gamma = gamma
            self.epsilon = epsilon
            self.accumulatedReturns = Array(repeating: 0, count: env.numEnvs)
            self.previousDones = Array(repeating: false, count: env.numEnvs)
        }

        public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
            let result = try env.reset(seed: seed, options: options)
            accumulatedReturns = Array(repeating: 0, count: numEnvs)
            previousDones = Array(repeating: false, count: numEnvs)
            return result
        }

        public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
            let result = try env.step(actions)
            let rewards = result.rewards.asType(.float32).asArray(Float.self)
            let dones = vectorDones(result)
            let skipsResetStep = autoresetMode == .nextStep

            var updated: [Float] = []
            updated.reserveCapacity(rewards.count)
            for index in rewards.indices {
                if skipsResetStep && previousDones[index] {
                    accumulatedReturns[index] = 0
                    continue
                }
                accumulatedReturns[index] = accumulatedReturns[index] * gamma + rewards[index]
                updated.append(accumulatedReturns[index])
            }
            if updateRunningMean && !updated.isEmpty {
                runningMeanStd.update(batch: MLXArray(updated))
            }

            let variance = runningMeanStd.variance.item(Float.self)
            let scale = 1 / (variance + epsilon).squareRoot()
            for index in dones.indices where dones[index] {
                accumulatedReturns[index] = 0
            }
            previousDones = dones

            return VectorStepResult(
                observations: result.observations,
                rewards: result.rewards.asType(.float32) * scale,
                terminations: result.terminations,
                truncations: result.truncations,
                infos: result.infos
            )
        }
    }
}

/// Per-slot `terminated || truncated` flags for a vector step.
func vectorDones(_ result: VectorStepResult) -> [Bool] {
    let terminations = result.terminations.asType(.bool).asArray(Bool.self)
    let truncations = result.truncations.asType(.bool).asArray(Bool.self)
    return zip(terminations, truncations).map { $0 || $1 }
}
