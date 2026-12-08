import CoreGraphics
import Foundation
import MLX

#if canImport(SwiftUI)
    import SwiftUI
    #if os(macOS)
        import AppKit
    #elseif os(iOS) || os(tvOS) || os(visionOS)
        import UIKit
    #endif
#endif

/// Frozen lake involves crossing a frozen lake from start to goal without falling into any holes
/// by walking over the frozen lake.
///
/// The player may not always move in the intended direction due to the slippery nature of the frozen lake.
///
/// ## Description
///
/// The game starts with the player at location `[0,0]` of the frozen lake grid world with the
/// goal located at the far extent of the world (e.g., `[3,3]` for the 4x4 environment).
///
/// Holes in the ice are distributed in set locations when using a pre-determined map
/// or in random locations when a random map is generated.
/// Randomly generated worlds will always have a path to the goal.
///
/// The player makes moves until they reach the goal or fall in a hole.
///
/// The lake is slippery (unless disabled) so the player may move perpendicular
/// to the intended direction sometimes (see `isSlippery` parameter).
///
/// ## Action Space
///
/// The action is an `Int` in the range `{0, 3}` indicating which direction to move the player:
///
/// | Action | Direction |
/// |--------|-----------|
/// | 0      | Left      |
/// | 1      | Down      |
/// | 2      | Right     |
/// | 3      | Up        |
///
/// ## Observation Space
///
/// The observation is an `Int` representing the player's current position as:
/// ```
/// current_row * ncols + current_col
/// ```
/// where both row and col start at 0.
///
/// For example, the goal position in the 4x4 map can be calculated as: `3 * 4 + 3 = 15`.
///
/// ## Starting State
///
/// The episode starts with the player in state `0` (location `[0, 0]`).
///
/// ## Rewards
///
/// Default reward schedule:
/// - Reach goal: **+1**
/// - Reach hole: **0**
/// - Reach frozen: **0**
///
/// ## Episode End
///
/// The episode ends if the following happens:
///
/// **Termination:**
/// 1. The player moves into a hole.
/// 2. The player reaches the goal at `max(nrow) * max(ncol) - 1`.
///
/// **Truncation:**
/// - When wrapped with ``TimeLimit``, the episode truncates after 100 steps (4x4) or 200 steps (8x8).
///
/// ## Information
///
/// `step()` and `reset()` return info with the following keys:
/// - `prob`: Transition probability for the state (affected by `isSlippery`).
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"`, `"ansi"`, or `"rgb_array"`).
/// - `desc`: Custom map as an array of strings (e.g., `["SFFF", "FHFH", "FFFH", "HFFG"]`).
/// - `map_name`: Predefined map name (`"4x4"` or `"8x8"`). Ignored if `desc` is provided.
/// - `isSlippery`: If `true`, the player moves in the intended direction with probability `successRate`,
///   otherwise moves perpendicular with equal probability.
/// - `successRate`: Probability of moving in the intended direction when `isSlippery` is `true` (default: 1/3).
///
/// ## Map Tiles
///
/// | Tile | Description |
/// |------|-------------|
/// | S    | Start       |
/// | F    | Frozen      |
/// | H    | Hole        |
/// | G    | Goal        |
///
/// ## Version History
///
/// - v1: Initial Swift port
/// Rewards for reaching each kind of FrozenLake tile, matching Gymnasium's `reward_schedule`.
public struct FrozenLakeRewardSchedule: Sendable, Equatable, Codable {
    /// Reward for reaching the goal (`G`).
    public var goal: Double
    /// Reward for falling into a hole (`H`).
    public var hole: Double
    /// Reward for landing on frozen ice or the start tile (`F`, `S`).
    public var frozen: Double

    /// Creates a reward schedule.
    public init(goal: Double = 1, hole: Double = 0, frozen: Double = 0) {
        self.goal = goal
        self.hole = hole
        self.frozen = frozen
    }

    /// Gymnasium's default `(1, 0, 0)`.
    public static let standard = FrozenLakeRewardSchedule()
}

/// Crossing a frozen lake from start to goal without falling into holes, like Gymnasium's `FrozenLake`.
///
/// The agent moves left, down, right or up on a grid of start (`S`), frozen (`F`), hole (`H`) and
/// goal (`G`) tiles. On a slippery lake it may move perpendicular to the chosen direction.
/// See <doc:FrozenLake>.
public final class FrozenLake: Env {
    private enum Direction: Int, CaseIterable {
        case left = 0
        case down = 1
        case right = 2
        case up = 3
    }

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    private func toMLX(_ state: Int) -> MLXArray {
        MLXArray([Int32(state)])
    }

    /// The built-in maps, keyed by name (`"4x4"`, `"8x8"`).
    public static let MAPS: [String: [String]] = [
        "4x4": ["SFFF", "FHFH", "FFFH", "HFFG"],
        "8x8": [
            "SFFFFFFF",
            "FFFFFFFF",
            "FFFHFFFF",
            "FFFFFHFF",
            "FFFHFFFF",
            "FHHFFFHF",
            "FHFFHFHF",
            "FFFHFFFG",
        ],
    ]

    /// Checks if a valid path exists from start (0,0) to goal using depth-first search.
    /// - Parameters:
    ///   - board: 2D array representing the map tiles
    ///   - maxSize: Size of the square grid
    /// - Returns: `true` if a path from start to goal exists
    private static func isValid(board: [[String]], maxSize: Int) -> Bool {
        var frontier: [Coord] = [Coord(row: 0, col: 0)]
        var discovered: Set<Coord> = []
        while !frontier.isEmpty {
            let coord: Coord? = frontier.popLast()
            if let coord = coord, !discovered.contains(coord) {
                discovered.insert(coord)
                let directions: [Coord] = [
                    Coord(row: 1, col: 0),
                    Coord(row: 0, col: 1),
                    Coord(row: -1, col: 0),
                    Coord(row: 0, col: -1),
                ]
                for direction in directions {
                    let newRow = coord.row + direction.row
                    let newCol = coord.col + direction.col

                    if newRow < 0 || newRow >= maxSize || newCol < 0 || newCol >= maxSize {
                        continue
                    }
                    if board[newRow][newCol] == "G" {
                        return true
                    }
                    if board[newRow][newCol] != "H" {
                        frontier.append(Coord(row: newRow, col: newCol))
                    }
                }
            }
        }
        return false
    }

    /// Generates a random valid map (one that has a path from start to goal).
    ///
    /// The map is generated by sampling frozen vs hole tiles with probability `p`,
    /// then validating connectivity using depth-first search. Generation repeats
    /// until a solvable map is produced.
    ///
    /// ```swift
    /// let randomMap = FrozenLake.generateRandomMap(size: 8, p: 0.8, seed: 42)
    /// let env = FrozenLake(desc: randomMap)
    /// ```
    ///
    /// - Parameters:
    ///   - size: Size of each side of the grid (default: 8)
    ///   - p: Probability that a tile is frozen (default: 0.8)
    ///   - seed: Optional seed for reproducible map generation
    /// - Returns: Array of strings representing a valid map
    public static func generateRandomMap(
        size: Int = 8,
        p: Float = 0.8,
        seed: Int? = nil
    ) -> [String] {
        precondition(size > 0, "Map size must be positive")
        precondition((0...1).contains(p), "Frozen-tile probability must be between zero and one")
        var valid: Bool = false
        var board: [[String]] = []
        var generator = SeededGenerator(
            seed: seed.map { UInt64(truncatingIfNeeded: $0) }
                ?? UInt64.random(in: 0...UInt64.max)
        )

        while !valid {
            board = []
            for _ in 0..<size {
                var row: [String] = []
                for _ in 0..<size {
                    row.append(generator.uniform(in: 0...1) < p ? "F" : "H")
                }
                board.append(row)
            }

            board[0][0] = "S"
            board[size - 1][size - 1] = "G"
            valid = Self.isValid(board: board, maxSize: size)

        }
        return board.map { $0.joined() }
    }

    /// Rendering metadata, keyed like Gymnasium's `metadata` dictionary.
    public static var metadata: [String: Any] {
        [
            "render_modes": ["human", "ansi", "rgb_array"],
            "render_fps": 4,
        ]
    }

    public let actionSpace: any Space
    public let observationSpace: any Space
    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private let descMatrix: [[Character]]
    private let nrow: Int
    private let ncol: Int

    #if canImport(SwiftUI)
        private var lastRGBFrame: CGImage?
    #endif

    /// One possible outcome of an action: its probability, next state, reward and whether it ends the episode.
    public typealias Transition = (prob: Double, nextState: Int, reward: Double, terminated: Bool)
    private let P: [[[Transition]]]

    private var s: Int
    private var lastAction: Int?

    private var generator: SeededGenerator?
    private let initialStates: [Int]

    private func prepareGenerator(with seed: UInt64?) {
        if let seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }
    }

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - desc: A custom map, one string per row, or `nil` to use `map_name`.
    ///   - map_name: The built-in map to use when `desc` is `nil`.
    ///   - isSlippery: Whether moves can slip perpendicular to the chosen direction.
    ///   - successRate: The probability of moving in the chosen direction on a slippery lake.
    ///   - rewardSchedule: The reward of each tile type.
    /// - Throws: ``GymnazoError`` when the map or success rate is invalid.
    public init(
        renderMode: RenderMode? = nil,
        desc: [String]? = nil,
        map_name: String = "4x4",
        isSlippery: Bool = true,
        successRate: Float = (1.0 / 3.0),
        rewardSchedule: FrozenLakeRewardSchedule = .standard
    ) throws {
        self.renderMode = renderMode
        let reward_schedule = (rewardSchedule.goal, rewardSchedule.hole, rewardSchedule.frozen)

        var mapDesc: [String]
        if let desc {
            try Self.validateMap(desc)
            mapDesc = desc
        } else {
            guard let namedMap = Self.MAPS[map_name] else {
                throw GymnazoError.invalidMap("Unknown map name '\(map_name)'")
            }
            mapDesc = namedMap
        }

        let mapChars: [[String.Element]] = mapDesc.map { Array($0) }
        let nrow = mapChars.count
        let ncol = mapChars[0].count
        self.nrow = nrow
        self.ncol = ncol
        self.descMatrix = mapChars

        let nA: Int = 4
        let nS: Int = nrow * ncol
        self.observationSpace = Discrete(n: nS)
        self.actionSpace = Discrete(n: nA)

        var initialStates: [Int] = []
        for r: Int in 0..<nrow {
            for c: Int in 0..<ncol {
                if mapChars[r][c] == "S" {
                    initialStates.append(r * ncol + c)
                }
            }
        }
        self.initialStates = initialStates
        let successProb: Double = Double(successRate)
        let failProb: Double = (1.0 - successProb) / 2.0

        func to_s(_ r: Int, _ c: Int) -> Int { r * ncol + c }

        func inc(_ r: Int, _ c: Int, _ a: FrozenLake.Direction) -> (Int, Int) {
            var newRow = r
            var newCol = c
            switch a {
            case .left: newCol = max(c - 1, 0)
            case .down: newRow = min(r + 1, nrow - 1)
            case .right: newCol = min(c + 1, ncol - 1)
            case .up: newRow = max(r - 1, 0)
            }
            return (newRow, newCol)
        }

        func update_prob_matrix(_ r: Int, _ c: Int, _ a: FrozenLake.Direction) -> (
            Int, Double, Bool
        ) {
            let (newRow, newCol) = inc(r, c, a)
            let newState = to_s(newRow, newCol)
            let newLetter = mapChars[newRow][newCol]
            let terminated = "GH".contains(newLetter)

            var reward = reward_schedule.2
            if newLetter == "G" {
                reward = reward_schedule.0
            } else if newLetter == "H" {
                reward = reward_schedule.1
            }

            return (newState, reward, terminated)
        }

        var P_temp: [[[Transition]]] = Array(
            repeating: Array(repeating: [], count: nA),
            count: nS
        )

        for r in 0..<nrow {
            for c in 0..<ncol {
                let s = to_s(r, c)
                for a_int in 0..<nA {
                    guard let a = FrozenLake.Direction(rawValue: a_int) else {
                        continue
                    }
                    var li: [Transition] = []
                    let letter = mapChars[r][c]

                    if "GH".contains(letter) {
                        li.append((prob: 1.0, nextState: s, reward: 0.0, terminated: true))
                    } else {
                        if isSlippery {
                            for b_int in [(a_int - 1 + 4) % 4, a_int, (a_int + 1) % 4] {
                                guard let b = FrozenLake.Direction(rawValue: b_int) else {
                                    continue
                                }
                                let p = (b == a) ? successProb : failProb
                                let (s_new, r_new, t_new) = update_prob_matrix(r, c, b)
                                li.append(
                                    (prob: p, nextState: s_new, reward: r_new, terminated: t_new))
                            }
                        } else {
                            let (s_new, r_new, t_new) = update_prob_matrix(r, c, a)
                            li.append(
                                (prob: 1.0, nextState: s_new, reward: r_new, terminated: t_new))
                        }
                    }
                    P_temp[s][a_int] = li
                }
            }
        }
        self.P = P_temp

        self.s = 0
        self.lastAction = nil
        self.generator = nil
    }

    /// Creates the environment with Gymnasium's default success rate and rewards.
    public convenience init(
        renderMode: RenderMode? = nil,
        desc: [String]? = nil,
        map_name: String = "4x4",
        isSlippery: Bool = true
    ) throws {
        try self.init(
            renderMode: renderMode,
            desc: desc,
            map_name: map_name,
            isSlippery: isSlippery,
            successRate: (1.0 / 3.0)
        )
    }

    private static let validTiles: Set<Character> = ["S", "F", "H", "G"]

    private static func validateMap(_ desc: [String]) throws {
        guard let firstRow = desc.first, !firstRow.isEmpty else {
            throw GymnazoError.invalidMap("Map description is empty")
        }

        let ncol = firstRow.count
        var hasStart = false
        var hasGoal = false

        for (i, row) in desc.enumerated() {
            guard row.count == ncol else {
                throw GymnazoError.invalidMap(
                    "Row \(i) has \(row.count) columns, expected \(ncol)"
                )
            }
            for tile in row {
                guard validTiles.contains(tile) else {
                    throw GymnazoError.invalidMap("Invalid tile '\(tile)'")
                }
                if tile == "S" { hasStart = true }
                if tile == "G" { hasGoal = true }
            }
        }

        guard hasStart else {
            throw GymnazoError.invalidMap("Map requires at least one start tile (S)")
        }
        guard hasGoal else {
            throw GymnazoError.invalidMap("Map requires at least one goal tile (G)")
        }
    }

    public func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {

        prepareGenerator(with: seed)
        guard var generator else {
            throw GymnazoError.invalidState("Missing random generator")
        }
        self.s = initialStates[Int.random(in: initialStates.indices, using: &generator)]
        self.generator = generator
        self.lastAction = nil

        return Reset(obs: toMLX(self.s), info: ["prob": 1.0])
    }

    public func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        guard actionSpace.contains(action) else {
            throw GymnazoError.invalidAction("Invalid action: \(a)")
        }
        let transitions = self.P[self.s][a]

        guard var generator else {
            throw GymnazoError.invalidState("Env must be seeded with reset(seed:)")
        }
        guard let i = generator.weightedIndex(transitions.map { $0.prob }) else {
            throw GymnazoError.invalidState("Transition probabilities are invalid")
        }
        self.generator = generator

        let (p, s, r, t) = transitions[i]

        self.s = s
        self.lastAction = a

        return Step(
            obs: toMLX(self.s), reward: r, terminated: t, truncated: false,
            info: ["prob": .double(p)])
    }

    /// returns an ansi representation of the current grid, independent of `render_mode`.
    public func renderAnsi() -> String {
        _renderText()
    }

    @discardableResult
    public func render() throws -> RenderOutput? {
        guard let mode = renderMode else {
            if let specId = spec?.id {
                print(
                    "[Gymnazo] render() called without renderMode. Set renderMode when creating \(specId)."
                )
            }
            return nil
        }

        switch mode {
        case .ansi:
            return .ansi(_renderText())
        case .human:
            #if canImport(SwiftUI)
                return .other(currentSnapshot)
            #else
                return nil
            #endif
        case .rgbArray:
            #if canImport(SwiftUI)
                return .frame(renderRGBArray())
            #else
                return nil
            #endif
        case .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            print("[Gymnazo] Unsupported renderMode \(mode.rawValue).")
            return nil
        }
    }

    private func _renderText() -> String {
        var rows: [String] = []
        for r in 0..<nrow {
            var cols: [String] = []
            for c in 0..<ncol {
                let idx = r * ncol + c
                var tile = descMatrix[r][c]
                if idx == s {
                    tile = tile == "H" ? "X" : "P"
                }
                cols.append(String(tile))
            }
            rows.append(cols.joined(separator: " "))
        }
        return rows.joined(separator: "\n")
    }

    #if canImport(SwiftUI)
        /// last rendered rgb frame when using the "rgb_array" render mode.
        public var latestRGBFrame: CGImage? {
            lastRGBFrame
        }

        /// Renders the current state as an image, or `nil` if drawing fails.
        public func renderRGBArray() -> CGImage? {
            let image = ToyTextImageRenderer.image(frozenLake: currentSnapshot)
            lastRGBFrame = image
            return image
        }

        /// snapshot of the current grid state for use with `FrozenLakeCanvasView`.
        public var currentSnapshot: FrozenLakeRenderSnapshot {
            FrozenLakeRenderSnapshot(
                rows: nrow,
                cols: ncol,
                tiles: descMatrix,
                playerIndex: s,
                lastAction: lastAction
            )
        }

        /// convenience for embedding the environment into a swiftui hierarchy.
        @MainActor
        public func humanView() -> FrozenLakeCanvasView {
            FrozenLakeCanvasView(snapshot: currentSnapshot)
        }
    #endif

}

#if canImport(SwiftUI)
    /// Snapshot of the lake grid used by SwiftUI renderers.
    public struct FrozenLakeRenderSnapshot: Sendable {
        /// The number of rows.
        public let rows: Int
        /// The number of columns.
        public let cols: Int
        /// The tile letters, row by row.
        public let tiles: [[Character]]
        /// The player's state index.
        public let playerIndex: Int
        /// The last action, or `nil` before the first step.
        public let lastAction: Int?

        func tile(at index: Int) -> Character {
            let row = index / cols
            let col = index % cols
            return tiles[row][col]
        }
    }

    /// SwiftUI Canvas view that renders a snapshot of FrozenLake.
    public struct FrozenLakeCanvasView: View {
        let snapshot: FrozenLakeRenderSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: FrozenLakeRenderSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                context.withCGContext { cgContext in
                    ToyTextImageRenderer.draw(
                        frozenLake: snapshot,
                        on: FrameCanvas(context: cgContext, size: size, origin: .topLeft)
                    )
                }
            }
            .aspectRatio(CGFloat(snapshot.cols) / CGFloat(snapshot.rows), contentMode: .fit)
        }
    }
#endif
