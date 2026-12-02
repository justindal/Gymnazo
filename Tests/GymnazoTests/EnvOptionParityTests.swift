import MLX
import Testing

@testable import Gymnazo

@Suite("Gymnasium env options and versioned ids")
struct EnvOptionParityTests {
    // MARK: - Versioned aliases

    @Test(arguments: GymnasiumAlias.all.map(\.id))
    func aliasesCarryGymnasiumSpecValues(id: String) async throws {
        let alias = try #require(GymnasiumAlias.all.first { $0.id == id })
        let mlx = try #require(await Gymnazo.registry()[id])
        let typed = try #require(await Gymnazo.valueRegistry()[id])

        #expect(mlx.maxEpisodeSteps == alias.maxEpisodeSteps)
        #expect(mlx.rewardThreshold == alias.rewardThreshold)
        #expect(typed.maxEpisodeSteps == alias.maxEpisodeSteps)
        #expect(typed.rewardThreshold == alias.rewardThreshold)
        #expect(mlx.metadata == EnvMetadata.bundled(id: alias.base))
        #expect(mlx.version != nil)

        var env = try await Gymnazo.make(id)
        _ = try env.reset(seed: 0)
        let value = try await Gymnazo.makeValue(id)
        _ = try await value.reset(seed: 0)
    }

    @Test
    func blackjackV1UsesSuttonAndBartoRules() async throws {
        let spec = try #require(await Gymnazo.registry()["Blackjack-v1"])
        #expect(spec.options["sab"] as? Bool == true)
        #expect(spec.options["natural"] as? Bool == false)
        #expect(await Gymnazo.registry()["Blackjack"]?.options.isEmpty == true)
    }

    @Test
    func aliasOptionsMergeUnderCallerOptions() async throws {
        let value = try await Gymnazo.makeValue(
            "CartPole-v1",
            options: ["sutton_barto_reward": true]
        )
        _ = try await value.reset(seed: 0)
        #expect(try await value.step(.discrete(1)).reward == 0)

        var env = try await Gymnazo.make("FrozenLake8x8-v1", options: ["is_slippery": false])
        let reset = try env.reset(seed: 0)
        #expect(reset.obs.item(Int.self) == 0)
        #expect(env.spec?.maxEpisodeSteps == 200)
    }

    @Test
    func versionedMetadataResolvesToBase() {
        #expect(EnvMetadata.bundled(id: "CartPole-v1") == EnvMetadata.bundled(id: "CartPole"))
        #expect(EnvMetadata.bundled(id: "MetroRunner-v0").renderFPS == 15)
        #expect(EnvMetadata.bundled(id: "Unknown-v2") == EnvMetadata())
    }

    @Test
    func unversionedSpecsHaveGymnasiumThresholds() async {
        let mlx = await Gymnazo.registry()
        let typed = await Gymnazo.valueRegistry()
        let expected: [String: Double] = [
            "CartPole": 475, "MountainCar": -110, "MountainCarContinuous": 90, "Acrobot": -100,
            "FrozenLake": 0.70, "FrozenLake8x8": 0.85, "Taxi": 8,
            "LunarLander": 200, "LunarLanderContinuous": 200, "CarRacing": 900,
        ]
        for (id, threshold) in expected {
            #expect(mlx[id]?.rewardThreshold == threshold, "\(id)")
            #expect(typed[id]?.rewardThreshold == threshold, "\(id)")
        }
    }

    // MARK: - Validation

    @Test(arguments: ["CartPole", "Taxi", "FrozenLake", "LunarLander", "FlappyBird", "CartPole-v1"])
    func unknownOptionsThrow(id: String) async {
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make(id, options: ["not_an_option": true])
        }
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.makeValue(id, options: ["not_an_option": true])
        }
    }

    @Test
    func mistypedOptionsThrow() async {
        let cases: [(String, EnvOptions)] = [
            ("CartPole", ["sutton_barto_reward": "yes"]),
            ("Taxi", ["rainy_probability": 1.5]),
            ("FrozenLake", ["reward_schedule": [1.0, 0.0]]),
            ("Acrobot", ["book_or_nips": "arxiv"]),
            ("Pendulum", ["g": "ten"]),
        ]
        for (id, options) in cases {
            await #expect(throws: GymnazoError.self, "\(id)") {
                _ = try await Gymnazo.make(id, options: options)
            }
            await #expect(throws: GymnazoError.self, "\(id)") {
                _ = try await Gymnazo.makeValue(id, options: options)
            }
        }
        #expect(throws: GymnazoError.self) {
            _ = try EnvOptionParser.renderMode(["render_mode": "pixels"])
        }
    }

    @Test
    func renderModeAcceptsGymnasiumStrings() async throws {
        let env = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array"])
        #expect(env.renderMode == .rgbArray)
    }

    @Test
    func customRegistrationsDoNotValidate() async throws {
        await Gymnazo.register(
            id: "OptionParityCustomCartPole",
            entryPoint: { _ in CartPole() },
            options: ["anything": 1]
        )
        let env = try await Gymnazo.make("OptionParityCustomCartPole", options: ["other": true])
        #expect(env.unwrapped is CartPole)
    }

    // MARK: - New options

    @Test
    func suttonBartoRewardMatchesGymnasium() async throws {
        var env = try await Gymnazo.make("CartPole", options: ["sutton_barto_reward": true])
        _ = try env.reset(seed: 3)
        var rewards: [Double] = []
        var terminated = false
        while !terminated && rewards.count < 500 {
            let step = try env.step(MLXArray(Int32(1)))
            rewards.append(step.reward)
            terminated = step.terminated
        }
        #expect(terminated)
        #expect(rewards.dropLast().allSatisfy { $0 == 0 })
        #expect(rewards.last == -1)

        var typed = try CartPoleValueEnvironment(suttonBartoReward: true)
        _ = try typed.resetValue(seed: 3, options: nil)
        var typedRewards: [Double] = []
        var typedTerminated = false
        while !typedTerminated && typedRewards.count < 500 {
            let step = try typed.stepValue(1)
            typedRewards.append(step.reward)
            typedTerminated = step.terminated
        }
        #expect(typedRewards == rewards)
    }

    @Test
    func frozenLakeRewardSchedule() async throws {
        let schedule: [Double] = [5.0, -1.0, -0.25]
        let cases: [(desc: [String], reward: Double, terminated: Bool)] = [
            (["SG"], 5, true),
            (["SHG"], -1, true),
            (["SFG"], -0.25, false),
        ]
        for testCase in cases {
            let options: EnvOptions = [
                "desc": testCase.desc, "is_slippery": false, "reward_schedule": schedule,
            ]
            var env = try await Gymnazo.make("FrozenLake", options: options)
            _ = try env.reset(seed: 0)
            let step = try env.step(MLXArray(Int32(2)))
            #expect(step.reward == testCase.reward)
            #expect(step.terminated == testCase.terminated)

            let typed = try await Gymnazo.makeValue("FrozenLake", options: options)
            _ = try await typed.reset(seed: 0)
            let typedStep = try await typed.step(.discrete(2))
            #expect(typedStep.reward == testCase.reward)
            #expect(typedStep.terminated == testCase.terminated)
        }
    }

    @Test
    func continuousOptionRoutesVariants() async throws {
        let lander = try await Gymnazo.make("LunarLander", options: ["continuous": true])
        #expect(lander.unwrapped is LunarLanderContinuous)
        let discreteLander = try await Gymnazo.make("LunarLanderContinuous", options: ["continuous": false])
        #expect(discreteLander.unwrapped is LunarLander)
        let car = try await Gymnazo.make("CarRacing", options: ["continuous": false])
        #expect(car.unwrapped is CarRacingDiscrete)
        #expect(try await Gymnazo.make("CarRacing-v3").unwrapped is CarRacing)

        let typedLander = try await Gymnazo.makeValue("LunarLander", options: ["continuous": true])
        #expect(!typedLander.actionSpace.containsValue(.discrete(0)))
        let typedCar = try await Gymnazo.makeValue("CarRacing", options: ["continuous": false])
        #expect(typedCar.actionSpace.containsValue(.discrete(4)))
    }

    @Test
    func acrobotBookOrNipsReachesMLXEnv() async throws {
        let env = try await Gymnazo.make("Acrobot", options: ["book_or_nips": "nips"])
        let acrobot = try #require(env.unwrapped as? Acrobot)
        #expect(acrobot.bookOrNips == "nips")
    }

    /// Gymnasium's rainy Taxi only drifts sideways when the intended move succeeds;
    /// a move into a wall or the grid edge leaves the taxi where it is.
    @Test
    func rainyTaxiStaysPutWhenBlocked() async throws {
        var mlxBlockedSteps = 0
        var typedBlockedSteps = 0
        for seed in UInt64(0)..<20 {
            var env = Taxi(isRainy: true)
            var state = try env.reset(seed: seed).obs.item(Int.self)
            for _ in 0..<40 {
                let next = try env.step(MLXArray(Int32(1))).obs.item(Int.self)
                if Taxi.decode(state).taxiRow == 0 {
                    #expect(next == state)
                    mlxBlockedSteps += 1
                }
                state = next
            }

            var typed = try TaxiValueEnvironment(isRainy: true)
            var typedState = try typed.resetValue(seed: seed, options: nil).observation
            for _ in 0..<40 {
                let next = try typed.stepValue(1).observation
                if Taxi.decode(typedState).taxiRow == 0 {
                    #expect(next == typedState)
                    typedBlockedSteps += 1
                }
                typedState = next
            }
        }
        #expect(mlxBlockedSteps > 100)
        #expect(typedBlockedSteps > 100)
    }

    @Test
    func taxiProbabilitiesAreConfigurable() async throws {
        var env = try await Gymnazo.make(
            "Taxi",
            options: ["is_rainy": true, "rainy_probability": 1.0]
        )
        var state = try env.reset(seed: 0).obs.item(Int.self)
        for _ in 0..<10 {
            let next = try env.step(MLXArray(Int32(0))).obs.item(Int.self)
            let before = Taxi.decode(state)
            let after = Taxi.decode(next)
            #expect(after.taxiCol == before.taxiCol)
            state = next
        }
    }
}
