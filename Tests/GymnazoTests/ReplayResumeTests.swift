import Foundation
import MLX
import Testing

@testable import Gymnazo

/// Observations of two equal frames that hold the number of the episode and of the step. Episodes
/// never end by themselves.
private struct NumberedEpisodesEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 1000, shape: [2, 2])
    let actionSpace: any Space
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var episode: Float = 0
    private var steps: Float = 0

    init(actionSpace: any Space, firstEpisode: Float = 0) {
        self.actionSpace = actionSpace
        episode = firstEpisode
    }

    private var observation: MLXArray { MLXArray([episode, steps, episode, steps], [2, 2]) }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        episode += 1
        steps = 0
        return Reset(obs: observation, info: [:])
    }

    mutating func step(_: MLXArray) throws -> Step {
        steps += 1
        return Step(
            obs: observation, reward: Double(steps), terminated: false, truncated: false, info: [:])
    }

    func render() throws -> RenderOutput? { nil }
    mutating func close() {}
}

extension ValueOffPolicyTraining {
    /// The observations and next observations of random transitions, one row for each.
    fileprivate func sampledObservations() throws -> [[Float]] {
        guard var buffer else { return [] }
        return try (0..<20).flatMap { _ in
            let sample = try buffer.sample(8)
            let values = MLX.concatenated([sample.obs, sample.nextObs], axis: 1)
                .asArray(Float.self)
            return stride(from: 0, to: values.count, by: 8).map { Array(values[$0..<($0 + 8)]) }
        }
    }
}

/// Training that stops in the middle of an episode goes on with a new episode, so the replay buffer
/// holds an episode without an end.
@Suite("Replay after resuming", .serialized)
struct ReplayResumeTests {
    private static let stack = ReplayBuffer.Configuration.FrameStackConfig(size: 2)

    /// Checks rows of `[episode, step]` for the two frames before and the two after a transition.
    private func expectSeparateEpisodes(_ rows: [[Float]], episodes: Set<Float>) {
        for row in rows {
            let (episode, step) = (row[2], row[3])
            #expect(
                row == [
                    episode, max(step - 1, 0), episode, step, episode, step, episode, step + 1,
                ])
        }
        #expect(Set(rows.map { $0[2] }) == episodes)
    }

    @Test(arguments: [false, true], [false, true])
    func dqnKeepsEpisodesApart(optimizeMemoryUsage: Bool, wraps: Bool) async throws {
        // The small sizes have just overwritten all of the first episode.
        let bufferSize = wraps ? (optimizeMemoryUsage ? 12 : 10) : 100
        let agent = try DQN(
            env: NumberedEpisodesEnvironment(actionSpace: Discrete(n: 2)),
            policyConfig: DQNPolicyConfig(netArch: [4], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: bufferSize, learningStarts: 1000,
                optimizeMemoryUsage: optimizeMemoryUsage,
                handleTimeoutTermination: !optimizeMemoryUsage, replayFrameStack: Self.stack),
            seed: 1)
        for steps in [6, 11, 16] {
            try await agent.learn(totalTimesteps: steps, callbacks: nil, resetProgress: false)
        }
        let episodes: Set<Float> = wraps ? [2, 3] : [1, 2, 3]
        expectSeparateEpisodes(try await agent.sampledObservations(), episodes: episodes)
    }

    @Test
    func trainingOnCopiesKeepsEpisodesApart() async throws {
        let agent = try DQN(
            env: NumberedEpisodesEnvironment(actionSpace: Discrete(n: 2)),
            policyConfig: DQNPolicyConfig(netArch: [4], featuresExtractor: .flatten),
            config: DQNConfig(
                learningStarts: 1000, optimizeMemoryUsage: true, handleTimeoutTermination: false,
                replayFrameStack: Self.stack),
            seed: 1)
        for (steps, firstEpisode) in [(6, 0), (12, 10)] {
            try await agent.learn(copies: 1, totalTimesteps: steps, resetProgress: false) {
                NumberedEpisodesEnvironment(
                    actionSpace: Discrete(n: 2), firstEpisode: Float(firstEpisode))
            }
        }
        let rows = try await agent.sampledObservations()
        expectSeparateEpisodes(rows, episodes: Set(rows.map { $0[2] }))
        #expect(Set(rows.map { $0[2] }).count == 2)
    }

    @Test(arguments: [false, true])
    func continuousAgentsKeepEpisodesApart(optimizeMemoryUsage: Bool) async throws {
        let config = OffPolicyConfig(
            bufferSize: 100, learningStarts: 1000, optimizeMemoryUsage: optimizeMemoryUsage,
            handleTimeoutTermination: !optimizeMemoryUsage, replayFrameStack: Self.stack)
        let sac = try SAC(
            env: NumberedEpisodesEnvironment(actionSpace: Box(low: -1, high: 1, shape: [1])),
            networksConfig: SACNetworksConfig(
                actor: SACActorConfig(netArch: .shared([4]), featuresExtractor: .flatten),
                critic: SACCriticConfig(netArch: [4], featuresExtractor: .flatten)),
            config: config, seed: 1)
        let td3 = try TD3(
            env: NumberedEpisodesEnvironment(actionSpace: Box(low: -1, high: 1, shape: [1])),
            policyConfig: TD3PolicyConfig(
                netArch: .shared([4]), featuresExtractor: .flatten),
            config: config, seed: 1)
        for steps in [6, 11] {
            try await sac.learn(totalTimesteps: steps, callbacks: nil, resetProgress: false)
            try await td3.learn(totalTimesteps: steps, callbacks: nil, resetProgress: false)
        }
        expectSeparateEpisodes(try await sac.sampledObservations(), episodes: [1, 2])
        expectSeparateEpisodes(try await td3.sampledObservations(), episodes: [1, 2])
    }

    @Test
    func checkpointsRememberWhereTrainingResumed() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let agent = try DQN(
            env: NumberedEpisodesEnvironment(actionSpace: Discrete(n: 2)),
            policyConfig: DQNPolicyConfig(netArch: [4], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 100, learningStarts: 1000, replayFrameStack: Self.stack),
            seed: 1)
        for steps in [6, 11] {
            try await agent.learn(totalTimesteps: steps, callbacks: nil, resetProgress: false)
        }
        try await agent.save(to: directory)
        let loaded = try await DQN.load(
            from: directory,
            env: NumberedEpisodesEnvironment(actionSpace: Discrete(n: 2), firstEpisode: 2))
        expectSeparateEpisodes(try await loaded.sampledObservations(), episodes: [1, 2])
        try await loaded.learn(totalTimesteps: 16, callbacks: nil, resetProgress: false)
        expectSeparateEpisodes(try await loaded.sampledObservations(), episodes: [1, 2, 3])
    }
}
