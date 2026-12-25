import Foundation
import Testing

@testable import Gymnazo

@Suite("Setting validation", .serialized)
struct SettingValidationTests {
    private func dqn(_ config: DQNConfig) throws -> DQN {
        try DQN(
            observationSpace: Box(low: -1, high: 1, shape: [2]), actionSpace: Discrete(n: 2),
            config: config, seed: 1)
    }

    private func ppo(_ config: PPOConfig) throws -> PPO {
        try PPO(
            observationSpace: Box(low: -1, high: 1, shape: [2]), actionSpace: Discrete(n: 2),
            config: config, seed: 1)
    }

    /// Checks that the error names `setting`.
    private func expectRejected(_ setting: String, _ make: () throws -> Void) {
        do {
            try make()
            Issue.record("Expected \(setting) to be rejected.")
        } catch GymnazoError.invalidConfiguration(let message) {
            #expect(message.contains(setting))
        } catch {
            Issue.record("Unexpected error for \(setting): \(error)")
        }
    }

    @Test
    func dqnRejectsSettingsOutOfRange() {
        let configs: [(String, DQNConfig)] = [
            ("bufferSize", DQNConfig(bufferSize: 0)),
            ("learningStarts", DQNConfig(learningStarts: -1)),
            ("batchSize", DQNConfig(batchSize: 0)),
            ("tau", DQNConfig(tau: 1.5)),
            ("gamma", DQNConfig(gamma: .nan)),
            ("gradientSteps", DQNConfig(gradientSteps: .fixed(0))),
            ("targetUpdateInterval", DQNConfig(targetUpdateInterval: 0)),
            ("explorationFraction", DQNConfig(explorationFraction: 2)),
            ("explorationInitialEps", DQNConfig(explorationInitialEps: -0.1)),
            ("explorationFinalEps", DQNConfig(explorationInitialEps: 0.1, explorationFinalEps: 0.2)),
            ("maxGradNorm", DQNConfig(maxGradNorm: 0)),
            ("optimizeMemoryUsage", DQNConfig(optimizeMemoryUsage: true)),
            (
                "optimizeMemoryUsage",
                DQNConfig(
                    bufferSize: 1, optimizeMemoryUsage: true, handleTimeoutTermination: false)
            ),
        ]
        for (setting, config) in configs {
            expectRejected(setting) { _ = try dqn(config) }
        }
    }

    @Test
    func ppoRejectsSettingsOutOfRange() {
        let configs: [(String, PPOConfig)] = [
            ("nSteps", PPOConfig(nSteps: 0)),
            ("batchSize", PPOConfig(batchSize: 0, normalizeAdvantage: false)),
            ("normalizeAdvantage", PPOConfig(batchSize: 1)),
            ("nEpochs", PPOConfig(nEpochs: 0)),
            ("gamma", PPOConfig(gamma: 1.1)),
            ("gaeLambda", PPOConfig(gaeLambda: -0.1)),
            ("clipRange", PPOConfig(clipRange: -0.2)),
            ("clipRangeVf", PPOConfig(clipRangeVf: 0)),
            ("entCoef", PPOConfig(entCoef: -1)),
            ("vfCoef", PPOConfig(vfCoef: -1)),
            ("maxGradNorm", PPOConfig(maxGradNorm: -1)),
            ("targetKL", PPOConfig(targetKL: 0)),
        ]
        for (setting, config) in configs {
            expectRejected(setting) { _ = try ppo(config) }
        }
        expectRejected("sdeSampleFreq") {
            _ = try PPO(
                observationSpace: Box(low: -1, high: 1, shape: [2]),
                actionSpace: Box(low: -1, high: 1, shape: [1]),
                config: PPOConfig(useSDE: true, sdeSampleFreq: 0), seed: 1)
        }
    }

    @Test
    func limitsAreAllowed() throws {
        _ = try dqn(
            DQNConfig(
                bufferSize: 2, learningStarts: 0, batchSize: 1, tau: 0, gamma: 0,
                explorationFraction: 0, explorationInitialEps: 0, explorationFinalEps: 0,
                maxGradNorm: nil, optimizeMemoryUsage: true, handleTimeoutTermination: false))
        _ = try ppo(
            PPOConfig(
                nSteps: 1, batchSize: 1, nEpochs: 1, gamma: 0, gaeLambda: 0, clipRange: 0,
                normalizeAdvantage: false, vfCoef: 0, maxGradNorm: 0))
    }

    @Test
    func loadingRejectsReplacementSettings() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }

        try await ppo(PPOConfig()).save(to: directory)
        await #expect(throws: GymnazoError.self) {
            _ = try await PPO.load(from: directory, config: PPOConfig(batchSize: 0))
        }

        try await dqn(DQNConfig()).save(to: directory)
        await #expect(throws: GymnazoError.self) {
            _ = try await DQN.load(
                from: directory, env: CartPole(), config: DQNConfig(targetUpdateInterval: 0))
        }
    }
}
