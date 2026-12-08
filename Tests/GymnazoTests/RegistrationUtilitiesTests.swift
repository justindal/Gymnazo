import MLX
import Testing

@testable import Gymnazo

@Suite("Registration utilities")
struct RegistrationUtilitiesTests {
    @Test
    func makeRenderModeArgumentReachesEnvironment() async throws {
        let env = try await Gymnazo.make("CartPole-v1", renderMode: .rgbArray)
        #expect(env.renderMode == .rgbArray)
        #expect(env.spec?.options["render_mode"] as? RenderMode == .rgbArray)
    }

    @Test
    func makeRenderModeArgumentOverridesOptions() async throws {
        let env = try await Gymnazo.make(
            "CartPole-v1",
            renderMode: .rgbArray,
            options: ["render_mode": "human"]
        )
        #expect(env.renderMode == .rgbArray)
    }

    @Test
    func makeRejectsRenderModeMissingFromMetadata() async throws {
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make("CartPole-v1", renderMode: .ansi)
        }
    }

    @Test
    func makeAutoresetWrapsEnvironment() async throws {
        let plain = try await Gymnazo.make("CartPole-v1")
        #expect(!(plain is AutoReset))
        #expect(plain.spec?.autoreset == false)

        let env = try await Gymnazo.make("CartPole-v1", autoreset: true)
        #expect(env is AutoReset)
        #expect(env.spec?.autoreset == true)
    }

    @Test
    func autoresetEnvironmentResetsAfterEpisodeEnds() async throws {
        var env = try await Gymnazo.make("CartPole-v1", maxEpisodeSteps: 2, autoreset: true)
        _ = try env.reset(seed: 3)
        _ = try env.step(MLXArray(Int32(0)))
        let last = try env.step(MLXArray(Int32(0)))
        #expect(last.truncated || last.terminated)
        #expect(last.info[EnvInfoKey.finalObservation] != nil)

        let next = try env.step(MLXArray(Int32(0)))
        #expect(!next.terminated && !next.truncated)
        #expect(next.reward == 0)
    }

    @Test
    func registeredAutoresetDefaultIsUsedByMake() async throws {
        let registry = GymnazoRegistry()
        await registry.register(
            id: "AutoresetCartPole-v0",
            entryPoint: { _ in CartPole() },
            maxEpisodeSteps: 10,
            autoreset: true
        )
        let env = try await registry.make("AutoresetCartPole-v0")
        #expect(env is AutoReset)
        let overridden = try await registry.make("AutoresetCartPole-v0", autoreset: false)
        #expect(!(overridden is AutoReset))
    }

    @Test
    func envSpecRoundTripsThroughJSON() async throws {
        let env = try await Gymnazo.make(
            "FrozenLake-v1",
            renderMode: .ansi,
            options: [
                "is_slippery": false,
                "desc": ["SF", "HG"],
                "reward_schedule": FrozenLakeRewardSchedule(goal: 2, hole: -1, frozen: 0),
            ]
        )
        let spec = try #require(env.spec)
        let json = try spec.toJSON(prettyPrinted: true)

        let rebuilt = try await EnvSpec.fromJSON(json)
        #expect(rebuilt.id == "FrozenLake-v1")
        #expect(rebuilt.maxEpisodeSteps == spec.maxEpisodeSteps)
        #expect(rebuilt.rewardThreshold == spec.rewardThreshold)
        #expect(rebuilt.metadata == spec.metadata)
        #expect(rebuilt.options["is_slippery"] as? Bool == false)
        #expect(rebuilt.options["desc"] as? [String] == ["SF", "HG"])
        #expect(rebuilt.options["render_mode"] as? String == "ansi")

        var remade = try await Gymnazo.make(rebuilt)
        #expect(remade.renderMode == .ansi)
        _ = try remade.reset(seed: 0)
    }

    @Test
    func envSpecJSONKeepsWrapperStack() async throws {
        let registry = GymnazoRegistry()
        let scale: @Sendable (any Env, EnvOptions) throws -> any Env = { env, options in
            let factor = (options["factor"] as? Double) ?? Double(options["factor"] as? Int ?? 1)
            return TransformReward(env: env) { $0 * factor }
        }
        await registry.register(
            EnvSpec(
                id: "ScaledCartPole-v0",
                entryPoint: { _ in CartPole() },
                maxEpisodeSteps: 5,
                additionalWrappers: [WrapperSpec(id: "scale", entryPoint: scale, options: ["factor": 2.0])]
            )
        )
        let spec = try #require(await registry.registeredSpec(for: "ScaledCartPole-v0"))
        let rebuilt = try await EnvSpec.fromJSON(try spec.toJSON(), registry: registry)
        #expect(rebuilt.additionalWrappers.map(\.id) == ["scale"])

        var env = try await registry.make(rebuilt)
        _ = try env.reset(seed: 1)
        #expect(try env.step(MLXArray(Int32(1))).reward == 2)
    }

    @Test
    func envSpecJSONNeedsWrapperEntryPoints() async throws {
        let json = """
            {"id": "CartPole-v1", "additional_wrappers": [{"id": "unknown", "options": {}}]}
            """
        await #expect(throws: GymnazoError.self) {
            _ = try await EnvSpec.fromJSON(json)
        }
    }

    @Test
    func envSpecJSONRejectsUnencodableOptions() throws {
        struct Opaque: Sendable {}
        let spec = EnvSpec(id: "X", entryPoint: { _ in CartPole() }, options: ["thing": Opaque()])
        #expect(throws: GymnazoError.self) {
            _ = try spec.toJSON()
        }
    }

    @Test
    func formattedRegistryGroupsByCategory() async throws {
        let text = await Gymnazo.formattedRegistry(columns: 2)
        #expect(text.contains("===== Classic Control ====="))
        #expect(text.contains("===== Toy Text ====="))
        #expect(text.contains("CartPole-v1"))

        let classicStart = try #require(text.range(of: "===== Classic Control ====="))
        let toyStart = try #require(text.range(of: "===== Toy Text ====="))
        #expect(toyStart.lowerBound < classicStart.lowerBound)

        let excluded = await Gymnazo.formattedRegistry(excludeGroups: ["Toy Text"])
        #expect(!excluded.contains("FrozenLake"))
    }

    @Test
    func formattedRegistryGroupsNamespaces() {
        let specs = [
            "MyGame/Maze-v0": EnvSpec(id: "MyGame/Maze-v0", entryPoint: { _ in CartPole() }),
            "Loose-v0": EnvSpec(id: "Loose-v0", entryPoint: { _ in CartPole() }),
        ]
        let text = Gymnazo.formatRegistry(specs, columns: 3, excludeGroups: [])
        #expect(text == "===== Other =====\nLoose-v0\n\n===== MyGame =====\nMyGame/Maze-v0")
    }
}
