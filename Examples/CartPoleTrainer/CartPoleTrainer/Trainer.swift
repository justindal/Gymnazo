import CoreGraphics
import Gymnazo
import MLX
import Observation

/// Trains a PPO agent on CartPole and shows it playing while it learns.
@MainActor
@Observable
final class Trainer {
    /// The mean score of the latest episodes at one point in training.
    struct Progress: Identifiable {
        let step: Int
        let score: Double
        var id: Int { step }
    }

    static let totalSteps = 100_000
    static let maxScore = 500

    /// The latest picture of the agent playing.
    private(set) var frame: CGImage?
    private(set) var progress: [Progress] = []
    private(set) var isTraining = false
    private(set) var errorMessage: String?

    private var latestScores: [Double] = []
    private var training: Task<Void, Never>?
    private var playing: Task<Void, Never>?

    /// Trains a new agent.
    func start() {
        stop()
        playing?.cancel()
        progress = []
        latestScores = []
        errorMessage = nil
        isTraining = true
        training = Task {
            do {
                try await train()
            } catch {
                if !Task.isCancelled { errorMessage = error.localizedDescription }
            }
            // After stop(), another agent may already be training.
            if !Task.isCancelled { isTraining = false }
        }
    }

    /// Stops training. The agent keeps playing with what it has learned.
    func stop() {
        training?.cancel()
        isTraining = false
    }

    private func train() async throws {
        #if targetEnvironment(simulator)
            // The Simulator has no GPU that MLX can use. The README explains the setup.
            compile(enable: false)
            try await Device.withDefaultDevice(.cpu) { @Sendable in
                try await self.trainAgent()
            }
        #else
            try await trainAgent()
        #endif
    }

    private func trainAgent() async throws {
        // The agent reads the shapes of its observations and actions from this environment.
        let agent = try PPO(
            env: try await Gymnazo.make("CartPole"),
            learningRate: ConstantLearningRate(1e-3),
            config: PPOConfig(nSteps: 128, batchSize: 128, nEpochs: 10)
        )
        try Task.checkCancellation()
        playing = Task {
            do {
                try await play(agent)
            } catch {
                if !Task.isCancelled { errorMessage = error.localizedDescription }
            }
        }

        // Several copies let the agent choose its actions in batches, which is faster.
        let environments = try (0..<8).map { _ in
            try TimeLimitValueEnvironment(
                CartPoleValueEnvironment(), maxEpisodeSteps: Self.maxScore)
        }
        try await agent.learn(
            environments: environments,
            totalTimesteps: Self.totalSteps,
            callbacks: LearnCallbacks(
                onStep: { step, _, _ in
                    if step.isMultiple(of: 1_000) { await self.recordProgress(at: step) }
                    return true
                },
                onEpisodeEnd: { score, _ in await self.recordScore(score) }
            )
        )
    }

    /// Plays one episode after another at normal speed, always with the agent's latest weights.
    private func play(_ agent: PPO) async throws {
        var environment = try await Gymnazo.make("CartPole", renderMode: .rgbArray)
        while true {
            var observation = try environment.reset().obs
            var isDone = false
            while !isDone {
                let action = try await agent.act(observation: observation.materialized())
                let step = try environment.step(action)
                observation = step.obs
                isDone = step.terminated || step.truncated
                frame = try environment.render()?.image
                // CartPole simulates 50 steps per second.
                try await Task.sleep(for: .milliseconds(20))
            }
        }
    }

    private func recordScore(_ score: Double) {
        latestScores = (latestScores + [score]).suffix(20)
    }

    private func recordProgress(at step: Int) {
        guard !latestScores.isEmpty else { return }
        let mean = latestScores.reduce(0, +) / Double(latestScores.count)
        progress.append(Progress(step: step, score: mean))
    }
}
