import Foundation
import MLX
import MLXNN
import MLXOptimizers

extension DQN {
    /// Saves the weights, configuration and training counters to `directory`.
    ///
    /// Restore them with `load(from:)`.
    public func save(to directory: URL) async throws {
        try writeCheckpoint(to: directory, includeBuffer: true)
    }

    func writeCheckpoint(to directory: URL, includeBuffer: Bool) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        try qNet.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.policy))
        try qNetTarget.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.target))

        if includeBuffer, let buffer {
            let bufferDir = directory.appendingPathComponent(CheckpointFiles.bufferDirectory)
            try buffer.save(to: bufferDir)
        }

        try OptimizerCheckpoint.save(optimizerSlots, to: directory)
        try NormalizationCheckpoint.save(env, to: directory)

        let checkpoint = AlgorithmCheckpoint(
            algorithmKind: .dqn,
            numTimesteps: numTimesteps,
            totalTimesteps: totalTimesteps,
            currentProgressRemaining: progressRemaining,
            learningRateSchedule: LearningRateScheduleData.from(learningRate),
            dqnConfig: config,
            dqnPolicyConfig: policyConfig,
            dqnOptimizerConfig: optimizerConfig,
            dqnObservationSpace: try SpaceDescriptor.from(space: qNet.observationSpace),
            dqnActionSpace: try SpaceDescriptor.from(space: qNet.actionSpace),
            explorationRate: explorationRate,
            numGradientSteps: gradientSteps,
            seed: randomSeed
        )
        try checkpoint.write(to: directory)
    }

    private var optimizerSlots: [OptimizerSlot] {
        [OptimizerSlot("policy", optimizer, qNet)]
    }

    private func restoreTrainingState(from directory: URL) throws {
        try OptimizerCheckpoint.restore(optimizerSlots, from: directory)
        if let env { try NormalizationCheckpoint.restore(env, from: directory) }
    }

    /// Throws for checkpoints of image agents from v0.16.2 and earlier.
    ///
    /// Those versions neither trained nor saved the features extractor, so the loaded agent would
    /// choose actions from random features.
    private static func checkFeaturesExtractorWeights(
        of policy: DQNPolicy, in directory: URL
    ) throws {
        guard !isCustomFeaturesExtractor(policy.featuresExtractor) else { return }
        let saved = try MLX.loadArrays(
            url: directory.appendingPathComponent(CheckpointFiles.policy))
        let hasEveryWeight = policy.parameters().flattened().allSatisfy { key, _ in
            !key.hasPrefix("featuresExtractor.") || saved[key] != nil
        }
        guard hasEveryWeight else {
            throw PersistenceError.invalidCheckpoint(
                "The checkpoint has no features extractor weights. Gymnazo v0.16.2 and earlier did not train or save them for DQN, so train the agent again."
            )
        }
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
        config overrideConfig: DQNConfig? = nil,
        learningRate overrideLearningRate: (any LearningRateSchedule)? = nil
    ) async throws -> DQN {
        try requireMLX()
        let checkpoint = try AlgorithmCheckpoint.read(from: directory)

        guard checkpoint.algorithmKind == .dqn else {
            throw PersistenceError.invalidCheckpoint(
                "Expected DQN checkpoint, got \(checkpoint.algorithmKind)")
        }

        if includeBuffer, let proposed = overrideConfig, let saved = checkpoint.dqnConfig {
            guard proposed.bufferSize == saved.bufferSize,
                proposed.optimizeMemoryUsage == saved.optimizeMemoryUsage,
                proposed.handleTimeoutTermination == saved.handleTimeoutTermination,
                proposed.replayFrameStack == saved.replayFrameStack
            else {
                throw PersistenceError.invalidCheckpoint(
                    "Replay layout changes require loading without replay data.")
            }
        }
        guard let dqnConfig = overrideConfig ?? checkpoint.dqnConfig else {
            throw PersistenceError.invalidCheckpoint("Missing DQN config")
        }
        try dqnConfig.validate()
        let policyConfig = checkpoint.dqnPolicyConfig ?? DQNPolicyConfig()
        let optimizerConfig = checkpoint.dqnOptimizerConfig ?? DQNOptimizerConfig()

        let spaces = try SpaceDescriptor.resolve(
            storedObservation: checkpoint.dqnObservationSpace,
            storedAction: checkpoint.dqnActionSpace,
            env: env
        )
        let observationSpace = try spaces.observation.makeSpace()
        guard let discrete = try spaces.action.makeSpace() as? Discrete else {
            throw PersistenceError.invalidCheckpoint("DQN requires a Discrete action space")
        }

        let schedule =
            overrideLearningRate ?? checkpoint.learningRateSchedule?.makeSchedule()
            ?? ConstantLearningRate(1e-4)

        let networks = try DQNNetworks(
            observationSpace: observationSpace,
            nActions: discrete.n,
            config: policyConfig
        )

        try checkFeaturesExtractorWeights(of: networks.qNet, in: directory)
        try networks.qNet.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.policy))
        try networks.qNetTarget.loadWeights(
            from: directory.appendingPathComponent(CheckpointFiles.target))
        eval(networks.qNet.parameters(), networks.qNetTarget.parameters())

        let optimizer = optimizerConfig.optimizer.makeScheduled(
            learningRate: Float(schedule.value(at: checkpoint.currentProgressRemaining)),
            schedule: schedule
        )

        var buf: ReplayBuffer?
        if includeBuffer {
            let bufferDir = directory.appendingPathComponent(CheckpointFiles.bufferDirectory)
            if FileManager.default.fileExists(atPath: bufferDir.path) {
                let bufferConfig = ReplayBuffer.Configuration(
                    bufferSize: dqnConfig.bufferSize,
                    optimizeMemoryUsage: dqnConfig.optimizeMemoryUsage,
                    handleTimeoutTermination: dqnConfig.handleTimeoutTermination,
                    frameStack: dqnConfig.replayFrameStack,
                    seed: checkpoint.seed
                )
                var buffer = try ReplayBuffer(
                    observationSpace:
                        try SpaceDescriptor
                        .from(space: networks.qNet.observationSpace)
                        .makeSpace(),
                    actionSpace:
                        try SpaceDescriptor
                        .from(space: networks.qNet.actionSpace)
                        .makeSpace(),
                    config: bufferConfig,
                    numEnvs: 1
                )
                try buffer.load(from: bufferDir)
                buf = buffer
            }
        }

        let agent = DQN(
            networks: networks,
            optimizer: optimizer,
            config: dqnConfig,
            policyConfig: policyConfig,
            optimizerConfig: optimizerConfig,
            learningRate: schedule,
            seed: checkpoint.seed,
            timesteps: checkpoint.numTimesteps,
            totalTimesteps: checkpoint.totalTimesteps,
            progressRemaining: checkpoint.currentProgressRemaining,
            explorationRate: checkpoint.explorationRate ?? dqnConfig.explorationInitialEps,
            gradientSteps: checkpoint.numGradientSteps ?? 0,
            buffer: buf,
            env: nil
        )

        if let env {
            try await agent.setEnv(env)
        }

        try await agent.restoreTrainingState(from: directory)

        return agent
    }
}
