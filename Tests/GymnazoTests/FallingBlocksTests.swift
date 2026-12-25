import MLX
import Testing

@testable import Gymnazo

@Suite("Falling Blocks environment")
struct FallingBlocksTests {
    /// The allowed action with the lowest, flattest and most solid board after it.
    static func carefulAction(
        _ environment: FallingBlocksValueEnvironment, mask: [Bool]
    ) throws -> Int {
        let width = mask.count / FallingBlocksModel.turnCount
        func cost(_ action: Int) throws -> Float {
            var copy = environment
            let values = try copy.stepValue(action).observation.elements
            let heights = values[0..<width]
            let holes = values[width..<(2 * width)].reduce(0, +)
            let steps = zip(heights, heights.dropFirst()).map { abs($0 - $1) }.reduce(0, +)
            return heights.reduce(0, +) + 6 * holes + 0.4 * steps
        }
        let costs = try mask.indices.filter { mask[$0] }.map { ($0, try cost($0)) }
        return try #require(costs.min { $0.1 < $1.1 }).0
    }

    @Test
    func registersBothFormsWithASmallBoard() async throws {
        let environment = try await Gymnazo.make("FallingBlocks")
        let typed = try await Gymnazo.makeValue("FallingBlocks")

        #expect(environment.spec?.maxEpisodeSteps == 1_000)
        #expect(environment.observationSpace.shape == [26])
        #expect((environment.actionSpace as? Discrete)?.n == 24)
        #expect(typed.observationSpace.flatDimension == 26)
        #expect(typed.actionSpace.flatDimension == 24)
    }

    @Test
    func readsCreationOptions() async throws {
        let options: EnvOptions = ["width": 10, "height": 20, "observes_board": true]
        let environment = try await Gymnazo.make("FallingBlocks", options: options)
        let typed = try await Gymnazo.makeValue("FallingBlocks", options: options)
        #expect(environment.observationSpace.shape == [214])
        #expect((environment.actionSpace as? Discrete)?.n == 40)
        #expect(typed.observationSpace.flatDimension == 214)
        #expect(typed.actionSpace.flatDimension == 40)

        for options in [["width": 3], ["height": 41], ["width": "6"], ["mines": 3]] as [EnvOptions]
        {
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.make("FallingBlocks", options: options)
            }
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.makeValue("FallingBlocks", options: options)
            }
        }
    }

    @Test
    func passesTheEnvironmentCheck() throws {
        for environment in [
            try FallingBlocks(), try FallingBlocks(width: 10, height: 20, observesBoard: true),
        ] {
            #expect(try Gymnazo.checkEnv(environment, skipRenderCheck: true).isEmpty)
        }
    }

    @Test
    func turnsAreTheDifferentClockwiseTurnsOfAPiece() {
        for piece in FallingBlocksPiece.allCases {
            var seen: [Set<[Int]>] = []
            var cells = piece.turns[0].cells.map { [$0.row, $0.column] }
            for _ in 0..<4 {
                if !seen.contains(Set(cells)) { seen.append(Set(cells)) }
                let height = (cells.map { $0[0] }.max() ?? 0) + 1
                cells = cells.map { [$0[1], height - 1 - $0[0]] }
            }
            #expect(cells.count == 4)
            #expect(piece.turns.map { Set($0.cells.map { [$0.row, $0.column] }) } == seen)
        }
    }

    @Test
    func aFullLineDisappearsAndTheRestMovesDown() throws {
        var environment = try FallingBlocks()
        for seed in 0..<1_000 {
            _ = try environment.reset(seed: UInt64(seed))
            let start = environment.currentSnapshot
            if start.piece == .i, start.nextPiece == .o { break }
        }
        try #require(environment.currentSnapshot.piece == .i)
        try #require(environment.currentSnapshot.nextPiece == .o)

        // The flat bar fills columns 0 to 3 of the bottom row, and the square fills 4 and 5.
        #expect(try environment.step(MLXArray(Int32(0))).reward == 0)
        let step = try environment.step(MLXArray(Int32(4)))
        #expect(step.reward == 1)

        let snapshot = environment.currentSnapshot
        #expect(snapshot.lines == 1)
        #expect(snapshot.score == 1)
        let filled = snapshot.cells.indices.filter { snapshot.cells[$0] != nil }
        #expect(filled == [11 * 6 + 4, 11 * 6 + 5])
        #expect(filled.allSatisfy { snapshot.cells[$0] == .o })
    }

    @Test
    func theMaskAllowsTheActionsThatPlaceThePiece() throws {
        var endings = 0
        for seed in 0..<10 {
            var environment = try FallingBlocks()
            var typed = try FallingBlocksValueEnvironment()
            let reset = try environment.reset(seed: UInt64(seed))
            let typedReset = try typed.resetValue(seed: UInt64(seed))
            var mask = try #require(reset.actionMask)
            #expect(typedReset.actionMask == mask)
            #expect(typedReset.observation.elements == reset.obs.asArray(Float.self))
            var generator = SeededGenerator(seed: UInt64(seed))

            while true {
                let before = environment.currentSnapshot
                // No piece is one column wide before it turns.
                #expect(!mask[5])
                for action in mask.indices {
                    var copy = environment
                    let step = try copy.step(MLXArray(Int32(action)))
                    #expect((copy.currentSnapshot != before) == mask[action])
                    if !mask[action] {
                        #expect(step.reward == 0)
                        #expect(!step.terminated)
                    }
                }

                let action = try #require(
                    mask.indices.filter { mask[$0] }.randomElement(using: &generator))
                let step = try environment.step(MLXArray(Int32(action)))
                let typedStep = try typed.stepValue(action)
                mask = try #require(step.actionMask)
                #expect(typedStep.actionMask == mask)
                #expect(typedStep.observation.elements == step.obs.asArray(Float.self))
                #expect(typedStep.reward == step.reward)
                #expect(typedStep.terminated == step.terminated)
                #expect(mask.contains(true) != step.terminated)
                if step.terminated {
                    endings += 1
                    #expect(environment.currentSnapshot.isGameOver)
                    #expect(throws: GymnazoError.self) {
                        _ = try environment.step(MLXArray(Int32(0)))
                    }
                    break
                }
            }
        }
        #expect(endings == 10)
    }

    @Test
    func clearingMoreLinesAtOnceEarnsMore() throws {
        var linesPerPiece: Set<Int> = []
        for seed in 0..<10 {
            var environment = try FallingBlocks()
            var typed = try FallingBlocksValueEnvironment()
            _ = try environment.reset(seed: UInt64(seed))
            var mask = try #require(try typed.resetValue(seed: UInt64(seed)).actionMask)
            var lines = 0
            var total = 0.0

            for pieces in 1...60 {
                let action = try Self.carefulAction(typed, mask: mask)
                let step = try typed.stepValue(action)
                _ = try environment.step(MLXArray(Int32(action)))
                mask = try #require(step.actionMask)
                let snapshot = environment.currentSnapshot

                let cleared = snapshot.lines - lines
                lines = snapshot.lines
                linesPerPiece.insert(cleared)
                let ending = step.terminated ? -1.0 : 0
                #expect(step.reward == [0, 1, 3, 5, 8][cleared] + ending)
                total += step.reward - ending
                #expect(Double(snapshot.score) == total)

                let filled = snapshot.cells.filter { $0 != nil }.count
                #expect(filled == pieces * 4 - lines * 6)
                for row in 0..<12 {
                    #expect(snapshot.cells[(row * 6)..<(row * 6 + 6)].contains(nil))
                }
                if step.terminated { break }
            }
        }
        #expect(linesPerPiece.isSuperset(of: [0, 1, 2]))
    }

    @Test
    func observationsDescribeTheBoardAndTheNextTwoPieces() throws {
        var summary = try FallingBlocks(width: 5, height: 9)
        var board = try FallingBlocks(width: 5, height: 9, observesBoard: true)
        var step = try summary.reset(seed: 8)
        var full = try board.reset(seed: 8)
        for _ in 0..<5 {
            let snapshot = summary.currentSnapshot
            #expect(board.currentSnapshot == snapshot)
            let columns = (0..<5).map { column in
                (0..<9).map { snapshot.cells[$0 * 5 + column] != nil }
            }
            let heights = columns.map { 9 - ($0.firstIndex(of: true) ?? 9) }
            let holes = zip(columns, heights).map { column, height in
                column.suffix(height).filter { !$0 }.count
            }
            let pieces = [snapshot.piece, snapshot.nextPiece].flatMap { shown in
                FallingBlocksPiece.allCases.map { $0 == shown ? Float(1) : 0 }
            }
            #expect(
                step.obs.asArray(Float.self) == (heights + holes).map { Float($0) / 9 } + pieces)
            #expect(
                full.obs.asArray(Float.self) == snapshot.cells.map { $0 == nil ? 0 : 1 } + pieces)

            let mask = try #require(step.actionMask)
            let action = try #require(mask.firstIndex(of: true))
            let next = try summary.step(MLXArray(Int32(action)))
            let nextFull = try board.step(MLXArray(Int32(action)))
            if next.terminated { break }
            step = Reset(obs: next.obs, info: next.info)
            full = Reset(obs: nextFull.obs, info: nextFull.info)
        }
    }

    @Test
    func theSameSeedGivesTheSamePieces() throws {
        func pieces(seed: UInt64) throws -> [FallingBlocksPiece] {
            var environment = try FallingBlocks()
            var mask = try #require(try environment.reset(seed: seed).actionMask)
            var pieces: [FallingBlocksPiece] = []
            while let action = mask.firstIndex(of: true) {
                pieces.append(environment.currentSnapshot.piece)
                mask = try #require(try environment.step(MLXArray(Int32(action))).actionMask)
            }
            return pieces
        }
        #expect(try pieces(seed: 4) == pieces(seed: 4))
        #expect(try pieces(seed: 4) != pieces(seed: 5))
    }

    @Test
    func rejectsInvalidActionsAndOptions() throws {
        var environment = try FallingBlocks()
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(0)))
        }
        #expect(throws: GymnazoError.self) {
            _ = try environment.reset(seed: 1, options: ["width": 8])
        }
        _ = try environment.reset(seed: 1)
        for action in [MLXArray(Int32(24)), MLXArray(Int32(-1)), MLXArray([Int32(0), 1])] {
            #expect(throws: GymnazoError.self) { _ = try environment.step(action) }
        }

        var typed = try FallingBlocksValueEnvironment()
        _ = try typed.resetValue(seed: 1)
        #expect(throws: GymnazoError.self) { _ = try typed.stepValue(24) }
        typed.close()
        #expect(throws: GymnazoError.self) { _ = try typed.stepValue(0) }
    }

    @Test
    func humanRenderReturnsTheSnapshot() throws {
        var environment = try FallingBlocks(renderMode: .human)
        _ = try environment.reset(seed: 5)
        guard case .other(let value) = try environment.render() else {
            Issue.record("Expected a snapshot render output")
            return
        }
        #expect(value as? FallingBlocksSnapshot == environment.currentSnapshot)
    }
}
