import Foundation
import MLX

#if canImport(SwiftUI)
    import SwiftUI
    import CoreGraphics
    #if os(macOS)
        import AppKit
    #elseif os(iOS) || os(tvOS) || os(visionOS)
        import UIKit
    #endif
#endif

/// Cliff walking involves crossing a gridworld from start to goal while avoiding falling off a cliff.
///
/// ## Description
///
/// The game starts with the player at location [3, 0] of the 4x12 grid world with the
/// goal located at [3, 11]. If the player reaches the goal the episode ends.
///
/// A cliff runs along [3, 1..10]. If the player moves to a cliff location it
/// returns to the start location with a -100 reward penalty.
///
/// The player makes moves until they reach the goal.
///
/// ```
/// o  o  o  o  o  o  o  o  o  o  o  o
/// o  o  o  o  o  o  o  o  o  o  o  o
/// o  o  o  o  o  o  o  o  o  o  o  o
/// S  C  C  C  C  C  C  C  C  C  C  G
/// ```
///
/// Adapted from Example 6.6 (page 132) from Reinforcement Learning: An Introduction
/// by Sutton and Barto.
///
/// ## Action Space
///
/// The action is an `Int` in the range `{0, 3}`:
///
/// | Action | Direction |
/// |--------|-----------|
/// | 0      | Up        |
/// | 1      | Right     |
/// | 2      | Down      |
/// | 3      | Left      |
///
/// ## Observation Space
///
/// There are 48 discrete states (4 rows x 12 columns).
/// The observation is encoded as: `row * 12 + col`
///
/// The starting position is state 36 (location [3, 0]).
/// The goal position is state 47 (location [3, 11]).
///
/// ## Starting State
///
/// The episode always starts with the player at state 36 (location [3, 0]).
///
/// ## Rewards
///
/// - **-1** per step
/// - **-100** for stepping on the cliff (then returns to start)
///
/// ## Episode End
///
/// The episode terminates when the player reaches state 47 (location [3, 11]).
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"`, `"ansi"`, or `"rgb_array"`).
/// - `isSlippery`: If `true`, the player has 1/3 probability each for intended direction, left, right.
///
/// ## Version History
///
/// - v1: initial implementation
public final class CliffWalking: Env {
    private static let numRows = 4
    private static let numCols = 12
    private static let numStates = numRows * numCols
    private static let numActions = 4

    /// The state the agent starts in.
    public static let startState = 36
    /// The state that ends the episode.
    public static let goalState = 47

    private static let positionDeltas: [(dRow: Int, dCol: Int)] = [
        (-1, 0),
        (0, 1),
        (1, 0),
        (0, -1),
    ]

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    private func toMLX(_ state: Int) -> MLXArray {
        MLXArray([Int32(state)])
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

    private let isSlippery: Bool
    private var cliff: [[Bool]]

    private typealias Transition = (prob: Double, nextState: Int, reward: Double, terminated: Bool)
    private var P: [[Int: [Transition]]]

    private var s: Int = 0
    private var lastAction: Int?

    private var generator: SeededGenerator?

    #if canImport(SwiftUI)
        private var lastRGBFrame: CGImage?
    #endif

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - isSlippery: Whether moves can slip perpendicular to the chosen direction.
    public init(
        renderMode: RenderMode? = nil,
        isSlippery: Bool = false
    ) {
        self.renderMode = renderMode
        self.isSlippery = isSlippery

        self.actionSpace = Discrete(n: Self.numActions)
        self.observationSpace = Discrete(n: Self.numStates)

        self.cliff = Array(
            repeating: Array(repeating: false, count: Self.numCols), count: Self.numRows)
        for col in 1..<(Self.numCols - 1) {
            cliff[3][col] = true
        }

        self.P = Array(repeating: [:], count: Self.numStates)

        for state in 0..<Self.numStates {
            let (row, col) = Self.stateToPosition(state)
            P[state] = [:]

            for action in 0..<Self.numActions {
                P[state][action] = calculateTransitionProb(row: row, col: col, action: action)
            }
        }
    }

    /// Returns the state index of a grid position.
    public static func positionToState(row: Int, col: Int) -> Int {
        row * numCols + col
    }

    /// Returns the grid position of a state index.
    public static func stateToPosition(_ state: Int) -> (row: Int, col: Int) {
        let row = state / numCols
        let col = state % numCols
        return (row, col)
    }

    private func limitCoordinates(row: Int, col: Int) -> (row: Int, col: Int) {
        let newRow = max(0, min(row, Self.numRows - 1))
        let newCol = max(0, min(col, Self.numCols - 1))
        return (newRow, newCol)
    }

    private func calculateTransitionProb(row: Int, col: Int, action: Int) -> [Transition] {
        let actions: [Int]
        if isSlippery {
            actions = [(action + 3) % 4, action, (action + 1) % 4]
        } else {
            actions = [action]
        }

        var outcomes: [Transition] = []
        let prob = 1.0 / Double(actions.count)

        for act in actions {
            let delta = Self.positionDeltas[act]
            let newRow = row + delta.dRow
            let newCol = col + delta.dCol
            let (limitedRow, limitedCol) = limitCoordinates(row: newRow, col: newCol)
            let newState = Self.positionToState(row: limitedRow, col: limitedCol)

            if cliff[limitedRow][limitedCol] {
                outcomes.append((prob, Self.startState, -100.0, false))
            } else {
                let isTerminated = newState == Self.goalState
                outcomes.append((prob, newState, -1.0, isTerminated))
            }
        }

        return outcomes
    }

    private func prepareGenerator(with seed: UInt64?) {
        if let seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }
    }

    public func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        prepareGenerator(with: seed)

        s = Self.startState
        lastAction = nil

        return Reset(obs: toMLX(s), info: ["prob": 1.0])
    }

    public func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        guard let transitions = P[s][a], !transitions.isEmpty else {
            throw GymnazoError.invalidState("Invalid state or action")
        }

        guard var generator else {
            throw GymnazoError.invalidState("Missing random generator")
        }
        guard let i = generator.weightedIndex(transitions.map { $0.prob }) else {
            throw GymnazoError.invalidState("Transition probabilities are invalid")
        }
        self.generator = generator

        let (p, newState, reward, terminated) = transitions[i]

        s = newState
        lastAction = a

        return Step(
            obs: toMLX(s),
            reward: reward,
            terminated: terminated,
            truncated: false,
            info: ["prob": .double(p)]
        )
    }

    /// Renders the grid as text.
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
        var lines: [String] = []

        for row in 0..<Self.numRows {
            var rowStr = ""
            for col in 0..<Self.numCols {
                let state = Self.positionToState(row: row, col: col)
                let cell: String

                if state == s {
                    cell = " x "
                } else if state == Self.goalState {
                    cell = " G "
                } else if state == Self.startState {
                    cell = " S "
                } else if cliff[row][col] {
                    cell = " C "
                } else {
                    cell = " o "
                }

                rowStr += cell
            }
            lines.append(rowStr)
        }

        var result = lines.joined(separator: "\n")
        result += "\nLegend: x=Player, S=Start, G=Goal, C=Cliff, o=Safe"

        return result
    }

    #if canImport(SwiftUI)
        /// The most recently rendered image.
        public var latestRGBFrame: CGImage? {
            lastRGBFrame
        }

        /// Renders the current state as an image, or `nil` if drawing fails.
        public func renderRGBArray() -> CGImage? {
            let image = ToyTextImageRenderer.image(cliffWalking: currentSnapshot)
            lastRGBFrame = image
            return image
        }

        /// The state needed to draw the current frame.
        public var currentSnapshot: CliffWalkingRenderSnapshot {
            let (row, col) = Self.stateToPosition(s)
            return CliffWalkingRenderSnapshot(
                playerRow: row,
                playerCol: col,
                lastAction: lastAction
            )
        }

        /// Returns a SwiftUI view of the current state.
        @MainActor
        public func humanView() -> CliffWalkingCanvasView {
            CliffWalkingCanvasView(snapshot: currentSnapshot)
        }
    #endif
}

#if canImport(SwiftUI)
    /// CliffWalking SwiftUI Snapshot
    public struct CliffWalkingRenderSnapshot: Sendable, Equatable {
        /// The player's row.
        public let playerRow: Int
        /// The player's column.
        public let playerCol: Int
        /// The last action, or `nil` before the first step.
        public let lastAction: Int?
    }

    /// SwiftUI Canvas view
    public struct CliffWalkingCanvasView: View {
        /// The state to draw.
        public let snapshot: CliffWalkingRenderSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: CliffWalkingRenderSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                context.withCGContext { cgContext in
                    ToyTextImageRenderer.draw(
                        cliffWalking: snapshot,
                        on: FrameCanvas(context: cgContext, size: size, origin: .topLeft)
                    )
                }
            }
            .frame(
                width: ToyTextImageRenderer.cliffWalkingSize.width,
                height: ToyTextImageRenderer.cliffWalkingSize.height
            )
        }
    }
#endif
