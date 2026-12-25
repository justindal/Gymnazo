import MLX
import Testing

@testable import Gymnazo

@Suite("Minesweeper environment", .serialized)
struct MinesweeperTests {
    /// Opens allowed cells at random until the game ends and returns the last step.
    static func playAtRandom(
        _ environment: inout MinesweeperValueEnvironment, seed: UInt64,
        eachStep: (Int, ValueStep<TensorValue<Float>>) throws -> Void = { _, _ in }
    ) throws -> ValueStep<TensorValue<Float>> {
        var generator = SeededGenerator(seed: seed)
        var mask = try #require(try environment.resetValue(seed: seed).actionMask)
        while true {
            let allowed = mask.indices.filter { mask[$0] }
            let action = try #require(allowed.randomElement(using: &generator))
            let step = try environment.stepValue(action)
            try eachStep(action, step)
            if step.terminated { return step }
            mask = try #require(step.actionMask)
        }
    }

    @Test
    func registersLegacyAndTypedEnvironments() async throws {
        let legacy = try await Gymnazo.make("Minesweeper")
        let typed = try await Gymnazo.makeValue("Minesweeper")

        #expect(legacy.spec?.id == "Minesweeper")
        #expect(legacy.observationSpace.shape == [50])
        #expect((legacy.actionSpace as? Discrete)?.n == 25)
        #expect(typed.id == "Minesweeper")
        #expect(typed.observationSpace.flatDimension == 50)
        #expect(typed.actionSpace.flatDimension == 25)
    }

    @Test
    func readsCreationOptions() async throws {
        let options: EnvOptions = ["width": 9, "height": 8, "mines": 10]
        let legacy = try await Gymnazo.make("Minesweeper", options: options)
        let typed = try await Gymnazo.makeValue("Minesweeper", options: options)
        #expect((legacy.actionSpace as? Discrete)?.n == 72)
        #expect(typed.actionSpace.flatDimension == 72)

        for wrong: EnvOptions in [
            ["width": 1], ["height": 31], ["mines": 0], ["mines": 25], ["mines": "3"],
            ["width": Int.max], ["bombs": 3],
        ] {
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.make("Minesweeper", options: wrong)
            }
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.makeValue("Minesweeper", options: wrong)
            }
        }
    }

    @Test
    func passesTheEnvironmentChecker() throws {
        #expect(try Gymnazo.checkEnv(Minesweeper(), skipRenderCheck: true).isEmpty)
    }

    @Test
    func theFirstCellIsNeverAMine() throws {
        // With 24 mines on 25 cells, any other placement would hit one.
        var environment = try MinesweeperValueEnvironment(mines: 24)
        for cell in 0..<25 {
            _ = try environment.resetValue(seed: UInt64(cell))
            let step = try environment.stepValue(cell)
            #expect(step.terminated)
            #expect(step.reward == 2)
            #expect(step.info["won"] == .bool(true))
        }
    }

    @Test
    func numbersCountTheMinesAroundACell() throws {
        for seed in 0..<50 as Range<UInt64> {
            var environment = try Minesweeper(width: 7, height: 4, mines: 6)
            _ = try environment.reset(seed: seed)
            var generator = SeededGenerator(seed: seed)
            while !environment.currentSnapshot.isGameOver {
                let closed = environment.currentSnapshot.cells.indices.filter {
                    environment.currentSnapshot.cells[$0] == .closed
                }
                let cell = try #require(closed.randomElement(using: &generator))
                _ = try environment.step(MLXArray(Int32(cell)))
            }

            let board = environment.currentSnapshot
            let mines = board.cells.map { $0 == .mine || $0 == .openedMine }
            #expect(mines.filter { $0 }.count == 6)
            for (index, cell) in board.cells.enumerated() {
                guard case .open(let number) = cell else { continue }
                let neighbors = board.cells.indices.filter {
                    $0 != index && abs($0 / 7 - index / 7) <= 1 && abs($0 % 7 - index % 7) <= 1
                }
                #expect(number == neighbors.filter { mines[$0] }.count)
                if number == 0 {
                    #expect(neighbors.allSatisfy { board.cells[$0] != .closed })
                }
            }
        }
    }

    @Test
    func rewardsMasksAndObservationsFollowTheBoard() throws {
        var environment = try MinesweeperValueEnvironment()
        var wins = 0
        for seed in 0..<200 as Range<UInt64> {
            var total = 0.0
            var safeCellsLeft = 22
            let last = try Self.playAtRandom(&environment, seed: seed) { _, step in
                total += step.reward
                let isOpen = (0..<25).map { step.observation.elements[$0 * 2] == 1 }
                guard case .discrete(let left)? = step.info["safe_cells_left"] else {
                    Issue.record("safe_cells_left is missing")
                    return
                }
                #expect(isOpen.filter { $0 }.count == 22 - left)
                #expect(
                    step.actionMask
                        == (step.terminated
                            ? [Bool](repeating: false, count: 25) : isOpen.map { !$0 }))
                if !step.terminated {
                    #expect(abs(step.reward - Double(safeCellsLeft - left) / 22) < 1e-9)
                }
                safeCellsLeft = left
            }
            if last.info["won"] == .bool(true) {
                wins += 1
                #expect(safeCellsLeft == 0)
                #expect(abs(total - 2) < 1e-9)
            } else {
                #expect(last.reward == -1)
                #expect(abs(total - (Double(22 - safeCellsLeft) / 22 - 1)) < 1e-9)
            }
        }
        #expect((1..<200).contains(wins))
    }

    @Test
    func openingAnOpenCellChangesNothing() throws {
        var environment = try Minesweeper()
        _ = try environment.reset(seed: 4)
        _ = try environment.step(MLXArray(Int32(12)))
        let before = environment.currentSnapshot
        try #require(!before.isGameOver)

        let step = try environment.step(MLXArray(Int32(12)))
        #expect(step.reward == 0)
        #expect(!step.terminated)
        #expect(environment.currentSnapshot == before)
    }

    @Test
    func theSeedDecidesTheMines() throws {
        func board(seed: UInt64) throws -> MinesweeperSnapshot {
            var environment = try Minesweeper(width: 9, height: 9, mines: 10)
            _ = try environment.reset(seed: seed)
            for cell in 0..<81 where !environment.currentSnapshot.isGameOver {
                _ = try environment.step(MLXArray(Int32(cell)))
            }
            return environment.currentSnapshot
        }
        #expect(try board(seed: 5) == board(seed: 5))
        #expect(try board(seed: 5) != board(seed: 6))

        // Resets without a seed go on to new boards.
        var environment = try MinesweeperValueEnvironment(width: 9, height: 9, mines: 10)
        _ = try environment.resetValue(seed: 5)
        var boards: Set<[Float]> = []
        for _ in 0..<5 {
            boards.insert(try environment.stepValue(40).observation.elements)
            _ = try environment.resetValue(seed: nil)
        }
        #expect(boards.count > 1)
    }

    @Test
    func typedEnvironmentMatchesLegacyTrace() throws {
        for seed in 0..<10 as Range<UInt64> {
            var legacy = try Minesweeper()
            var typed = try MinesweeperValueEnvironment()
            let reset = try legacy.reset(seed: seed)
            #expect(reset.obs.asArray(Float.self) == [Float](repeating: 0, count: 50))
            #expect(reset.actionMask == [Bool](repeating: true, count: 25))

            _ = try Self.playAtRandom(&typed, seed: seed) { action, typedStep in
                let step = try legacy.step(MLXArray(Int32(action)))
                #expect(legacy.observationSpace.contains(step.obs))
                #expect(step.obs.asArray(Float.self) == typedStep.observation.elements)
                #expect(step.reward == typedStep.reward)
                #expect(step.terminated == typedStep.terminated)
                #expect(step.actionMask == typedStep.actionMask)
                #expect(step.info["won"]?.bool == (typedStep.info["won"] == .bool(true)))
            }
        }
    }

    @Test
    func rejectsInvalidActionsAndStepsOutsideAnEpisode() throws {
        var environment = try Minesweeper(mines: 24)
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(0)))
        }
        _ = try environment.reset(seed: 3)
        for action in [
            MLXArray(Int32(-1)), MLXArray(Int32(25)), MLXArray([Int32(0), 1]), MLXArray(Float(0)),
        ] {
            #expect(throws: GymnazoError.self) {
                _ = try environment.step(action)
            }
        }
        #expect(try environment.step(MLXArray(Int32(7))).terminated)
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(8)))
        }
        #expect(throws: GymnazoError.self) {
            _ = try environment.reset(seed: 3, options: ["mines": 2])
        }

        var typed = try MinesweeperValueEnvironment()
        _ = try typed.resetValue(seed: 3)
        #expect(throws: GymnazoError.self) {
            _ = try typed.stepValue(25)
        }
        typed.close()
        #expect(throws: GymnazoError.self) {
            _ = try typed.resetValue(seed: 3)
        }
    }

    @Test
    func textFrameShowsTheBoard() throws {
        let playing = MinesweeperSnapshot(
            width: 3, height: 2, mineCount: 1, safeCellsLeft: 3,
            cells: [.open(0), .open(1), .closed, .open(0), .closed, .closed], isGameOver: false)
        #expect(playing.text == ". 1 #\n. # #")
        let lost = MinesweeperSnapshot(
            width: 2, height: 2, mineCount: 2, safeCellsLeft: 1,
            cells: [.open(2), .openedMine, .mine, .closed], isGameOver: true)
        #expect(lost.text == "2 X\n* #")
        #expect(!lost.isWon)

        var environment = try Minesweeper(renderMode: .ansi)
        _ = try environment.reset(seed: 1)
        guard case .ansi(let text)? = try environment.render() else {
            Issue.record("Expected a text frame")
            return
        }
        #expect(text == [String](repeating: "# # # # #", count: 5).joined(separator: "\n"))
    }

    /// A board with 3 × 3 cells and one mine can always be solved without a guess, and random play
    /// wins about half of the games.
    @Test
    func learnsToBeatRandomPlay() async throws {
        var board = try MinesweeperValueEnvironment(width: 3, height: 3, mines: 1)
        var randomWins = 0
        for seed in 0..<500 as Range<UInt64> {
            let last = try Self.playAtRandom(&board, seed: seed)
            if last.info["won"] == .bool(true) { randomWins += 1 }
        }

        let agent = try TabularAgent(
            env: ValueEnvAdapter(NumberedMinesweeper()), updateRule: .qLearning,
            config: TabularConfig(gamma: 1, epsilonDecay: 0.998), seed: 2)
        try await agent.learn(totalTimesteps: 3_000, callbacks: nil as LearnCallbacks?)
        let result = try await agent.evaluate(on: NumberedMinesweeper(), episodes: 500)
        // Only a won game returns 2.
        let agentWins = result.episodeRewards.filter { $0 > 1.5 }.count
        #expect(randomWins < 300)
        #expect(agentWins > 450)
    }
}

/// A board with 3 × 3 cells and one mine whose observation is a single number, for tabular agents.
private struct NumberedMinesweeper: ValueEnvironment {
    let valueObservationSpace: DiscreteValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var board: MinesweeperValueEnvironment

    init() throws {
        board = try MinesweeperValueEnvironment(width: 3, height: 3, mines: 1)
        // Each cell is closed, or open with no mine or one mine around it.
        valueObservationSpace = try DiscreteValueSpace(n: 19_683)
        valueActionSpace = board.valueActionSpace
    }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<Int> {
        let reset = try board.resetValue(seed: seed, options: options)
        return ValueReset(observation: Self.number(reset.observation), info: reset.info)
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<Int> {
        let step = try board.stepValue(action)
        return ValueStep(
            observation: Self.number(step.observation), reward: step.reward,
            terminated: step.terminated, truncated: step.truncated, info: step.info)
    }

    private static func number(_ observation: TensorValue<Float>) -> Int {
        (0..<9).reduce(0) { number, cell in
            let isOpen = observation.elements[cell * 2] == 1
            let touchesMine = observation.elements[cell * 2 + 1] > 0
            return number * 3 + (isOpen ? (touchesMine ? 2 : 1) : 0)
        }
    }
}
