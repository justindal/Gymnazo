import Foundation
import MLX
import MLXNN
import MLXOptimizers

extension TD3 {
    /// Saves the weights, configuration and training counters to `directory`.
    ///
    /// Restore them with `load(from:)`.
    public func save(to directory: URL) async throws {
        try writeCheckpoint(to: directory, includeBuffer: true)
    }

    func writeCheckpoint(to directory: URL, includeBuffer: Bool) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        try actor.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.policy))
        try targetActor.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.target))
        try critic.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.critic))
        try targetCritic.saveWeights(
            to: directory.appendingPathComponent(CheckpointFiles.criticTarget))

        if includeBuffer, let buffer {
            let bufferDir = directory.appendingPathComponent(CheckpointFiles.bufferDirectory)
            try buffer.save(to: bufferDir)
        }

        try OptimizerCheckpoint.save(optimizerSlots, to: directory)
        try NormalizationCheckpoint.save(env, to: directory)

        let checkpoint = AlgorithmCheckpoint(
            algorithmKind: .td3,
            numTimesteps: numTimesteps,
            totalTimesteps: totalTimesteps,
            currentProgressRemaining: progressRemaining,
            learningRateSchedule: LearningRateScheduleData.from(learningRate),
            offPolicyConfig: offPolicyConfig,
            td3PolicyConfig: policyConfig,
            td3AlgorithmConfig: algorithmConfig,
            td3ObservationSpace: try SpaceDescriptor.from(space: policy.observationSpace),
            td3ActionSpace: try SpaceDescriptor.from(space: policy.actionSpace),
            numGradientSteps: gradientSteps,
            seed: randomSeed
        )
        try checkpoint.write(to: directory)
    }

    private var optimizerSlots: [OptimizerSlot] {
        [
            OptimizerSlot("actor", policy.actorOptimizer, actor),
            OptimizerSlot("critic", policy.criticOptimizer, critic),
        ]
    }

    private func restoreTrainingState(from directory: URL) throws {
        try OptimizerCheckpoint.restore(optimizerSlots, from: directory)
        if let env { try NormalizationCheckpoint.restore(env, from: directory) }
    }

    /// Loads learned weights and counters, optionally replacing learning settings.
    /// Optimizer state is restored when the checkpoint has it. Policy architecture is retained.
    /// Statistics saved from normalization wrappers replace those of the matching wrappers in `env`.
    /// Restoring replay data requires unchanged capacity, storage mode and frame stacking.
    ///
    /// Without `env`, the agent can choose actions but not train or evaluate until `setEnv(_:)`.
    /// Checkpoints from v0.16 and earlier don't contain the agent's spaces and need `env`.
    public static func load(
        from directory: URL,
        env: sending (any Env)? = nil,
        includeBuffer: Bool = true,
        config overrideConfig: OffPolicyConfig? = nil,
        learningRate overrideLearningRate: (any LearningRateSchedule)? = nil
    ) async throws -> TD3 {
        try requireMLX()
        let checkpoint = try AlgorithmCheckpoint.read(from: directory)

        guard checkpoint.algorithmKind == .td3 else {
            throw PersistenceError.invalidCheckpoint(
                "Expected TD3 checkpoint, got \(checkpoint.algorithmKind)"
            )
        }

        if includeBuffer, let proposed = overrideConfig, let saved = checkpoint.offPolicyConfig {
            guard proposed.bufferSize == saved.bufferSize,
                proposed.optimizeMemoryUsage == saved.optimizeMemoryUsage,
                proposed.handleTimeoutTermination == saved.handleTimeoutTermination,
                proposed.replayFrameStack == saved.replayFrameStack
            else {
                throw PersistenceError.invalidCheckpoint(
                    "Replay layout changes require loading without replay data.")
            }
        }
        guard let offPolicyConfig = overrideConfig ?? checkpoint.offPolicyConfig else {
            throw PersistenceError.invalidCheckpoint("Missing off-policy config")
        }

        try offPolicyConfig.validate()

        let schedule =
            overrideLearningRate ?? checkpoint.learningRateSchedule?.makeSchedule()
            ?? ConstantLearningRate(1e-3)
        let policyConfig = checkpoint.td3PolicyConfig ?? TD3PolicyConfig()
        let algorithmConfig = checkpoint.td3AlgorithmConfig ?? TD3AlgorithmConfig()
        let spaces = try SpaceDescriptor.resolve(
            storedObservation: checkpoint.td3ObservationSpace,
            storedAction: checkpoint.td3ActionSpace,
            env: env
        )

        let policy = try TD3Policy(
            observationSpace: spaces.observation.makeSpace(),
            actionSpace: spaces.action.makeSpace(),
            learningRateSchedule: schedule,
            config: policyConfig
        )

        try policy.actor.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.policy)
        )
        try policy.actorTarget.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.target)
        )
        try policy.critic.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.critic)
        )
        try policy.criticTarget.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.criticTarget)
        )
        eval(
            policy.actor.parameters(),
            policy.actorTarget.parameters(),
            policy.critic.parameters(),
            policy.criticTarget.parameters()
        )

        var replayBuffer: ReplayBuffer?
        if includeBuffer {
            let bufferDir = directory.appendingPathComponent(CheckpointFiles.bufferDirectory)
            if FileManager.default.fileExists(atPath: bufferDir.path) {
                let bufferConfig = ReplayBuffer.Configuration(
                    bufferSize: offPolicyConfig.bufferSize,
                    optimizeMemoryUsage: offPolicyConfig.optimizeMemoryUsage,
                    handleTimeoutTermination: offPolicyConfig.handleTimeoutTermination,
                    frameStack: offPolicyConfig.replayFrameStack,
                    seed: checkpoint.seed
                )
                var buffer = try ReplayBuffer(
                    observationSpace:
                        try SpaceDescriptor
                        .from(space: policy.observationSpace)
                        .makeSpace(),
                    actionSpace:
                        try SpaceDescriptor
                        .from(space: policy.actionSpace)
                        .makeSpace(),
                    config: bufferConfig,
                    numEnvs: 1
                )
                try buffer.load(from: bufferDir)
                replayBuffer = buffer
            }
        }

        let agent = TD3(
            policy: policy,
            offPolicyConfig: offPolicyConfig,
            policyConfig: policyConfig,
            algorithmConfig: algorithmConfig,
            learningRate: schedule,
            seed: checkpoint.seed,
            timesteps: checkpoint.numTimesteps,
            totalTimesteps: checkpoint.totalTimesteps,
            progressRemaining: checkpoint.currentProgressRemaining,
            gradientSteps: checkpoint.numGradientSteps ?? 0,
            buffer: replayBuffer,
            env: nil
        )

        if let env {
            try await agent.setEnv(env)
        }

        try await agent.restoreTrainingState(from: directory)

        return agent
    }
}
