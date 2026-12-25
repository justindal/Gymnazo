import Foundation
import MLX

extension TabularAgent {
    /// Saves the weights, configuration and training counters to `directory`.
    ///
    /// Restore them with `load(from:)`.
    public func save(to directory: URL) async throws {
        try writeCheckpoint(to: directory, includeBuffer: true)
    }

    func writeCheckpoint(to directory: URL, includeBuffer: Bool) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        try MLX.save(
            arrays: ["q_table": table],
            url: directory.appendingPathComponent(CheckpointFiles.qTable)
        )

        try NormalizationCheckpoint.save(env, to: directory)

        let kind: AlgorithmKind = updateRule == .sarsa ? .sarsa : .qLearning

        let checkpoint = AlgorithmCheckpoint(
            algorithmKind: kind,
            numTimesteps: numTimesteps,
            totalTimesteps: 0,
            currentProgressRemaining: 0,
            learningRateSchedule: nil,
            tabularConfig: config,
            explorationRate: epsilon,
            nStates: numStates,
            nActions: numActions,
            stateStrides: strides.isEmpty ? nil : strides
        )
        try checkpoint.write(to: directory)
    }

    /// Loads learned weights and counters, optionally replacing learning settings.
    /// Statistics saved from normalization wrappers replace those of the matching wrappers in `env`.
    public static func load(
        from directory: URL,
        env: sending (any Env)? = nil,
        config overrideConfig: TabularConfig? = nil
    ) throws -> TabularAgent {
        try requireMLX()
        let checkpoint = try AlgorithmCheckpoint.read(from: directory)

        guard checkpoint.algorithmKind == .qLearning || checkpoint.algorithmKind == .sarsa else {
            throw PersistenceError.invalidCheckpoint(
                "Expected tabular checkpoint, got \(checkpoint.algorithmKind)")
        }

        guard let savedConfig = overrideConfig ?? checkpoint.tabularConfig else {
            throw PersistenceError.invalidCheckpoint("Missing tabular config")
        }

        guard let nStates = checkpoint.nStates, let nActions = checkpoint.nActions else {
            throw PersistenceError.invalidCheckpoint("Missing nStates or nActions")
        }

        if let env {
            let isTabular =
                env.observationSpace is Discrete
                || (env.observationSpace as? Tuple)?.spaces.allSatisfy { $0 is Discrete } == true
            guard isTabular, let environmentActions = (env.actionSpace as? Discrete)?.n else {
                throw PersistenceError.invalidCheckpoint(
                    "Tabular checkpoints need a Discrete or Tuple(Discrete...) observation space "
                        + "and a Discrete action space.")
            }
            let states = try TabularAgent.stateSpaceInfo(from: env.observationSpace)
            guard states.numStates == nStates, environmentActions == nActions else {
                throw PersistenceError.invalidCheckpoint(
                    "The checkpoint's Q-table is \(nStates)×\(nActions), but the environment has "
                        + "\(states.numStates) states and \(environmentActions) actions.")
            }
            if let strides = checkpoint.stateStrides, strides != states.strides {
                throw PersistenceError.invalidCheckpoint(
                    "The checkpoint's Tuple observation sizes do not match the environment's.")
            }
        }

        let updateRule: UpdateRule = checkpoint.algorithmKind == .sarsa ? .sarsa : .qLearning
        let explorationRate = checkpoint.explorationRate ?? savedConfig.epsilon

        let loaded = try MLX.loadArrays(
            url: directory.appendingPathComponent(CheckpointFiles.qTable))
        let qTable: MLXArray
        if let table = loaded["q_table"] {
            guard table.shape == [nStates, nActions] else {
                throw PersistenceError.invalidCheckpoint(
                    "The Q-table has shape \(table.shape), expected [\(nStates), \(nActions)].")
            }
            qTable = table
        } else {
            qTable = MLX.zeros([nStates, nActions])
        }

        let savedStrides: [Int]
        if let s = checkpoint.stateStrides, !s.isEmpty {
            savedStrides = s
        } else if let env {
            savedStrides = try TabularAgent.stateSpaceInfo(from: env.observationSpace).strides
        } else {
            savedStrides = []
        }

        if let env { try NormalizationCheckpoint.restore(env, from: directory) }

        let agent = TabularAgent(
            updateRule: updateRule,
            config: savedConfig,
            numStates: nStates,
            numActions: nActions,
            seed: checkpoint.seed,
            stateStrides: savedStrides,
            qTable: qTable,
            timesteps: checkpoint.numTimesteps,
            explorationRate: explorationRate,
            env: env
        )

        return agent
    }
}
