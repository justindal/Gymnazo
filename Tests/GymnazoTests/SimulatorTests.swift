#if targetEnvironment(simulator)
    import Foundation
    import Testing

    @testable import Gymnazo

    @Suite("iOS Simulator", .serialized)
    struct SimulatorTests {
        @Test
        func makeThrows() async {
            await #expect(throws: GymnazoError.self) { _ = try await Gymnazo.make("CartPole") }
        }

        @Test
        func typedEnvironmentRuns() async throws {
            let env = try await Gymnazo.makeValue("CartPole")
            _ = try await env.reset(seed: 1)
        }

        @Test
        func agentsThrow() {
            // Box can't be created here, so SAC and TD3, which need one, are left out.
            #expect(throws: GymnazoError.self) {
                try DQN(observationSpace: Discrete(n: 3), actionSpace: Discrete(n: 2))
            }
            #expect(throws: GymnazoError.self) {
                try PPO(observationSpace: Discrete(n: 3), actionSpace: Discrete(n: 2))
            }
        }

        @Test
        func loadingThrows() async {
            let folder = URL.temporaryDirectory
            await #expect(throws: GymnazoError.self) { _ = try await DQN.load(from: folder) }
            #expect(throws: GymnazoError.self) { _ = try TabularAgent.load(from: folder) }
        }
    }
#endif
