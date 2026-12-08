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

/// The Taxi Problem involves navigating to passengers in a grid world,
/// picking them up and dropping them off at one of four locations.
///
/// ## Description
///
/// There are four designated pick-up and drop-off locations (Red, Green, Yellow and Blue)
/// in the 5x5 grid world. The taxi starts off at a random square and the passenger at one
/// of the designated locations.
///
/// The goal is to move the taxi to the passenger's location, pick up the passenger,
/// move to the passenger's desired destination, and drop off the passenger.
/// Once the passenger is dropped off, the episode ends.
///
/// Map:
/// ```
/// +---------+
/// |R: | : :G|
/// | : | : : |
/// | : : : : |
/// | | : | : |
/// |Y| : |B: |
/// +---------+
/// ```
///
/// ## Action Space
///
/// The action is an `Int` in the range `{0, 5}`:
///
/// | Action | Meaning   |
/// |--------|-----------|
/// | 0      | South     |
/// | 1      | North     |
/// | 2      | East      |
/// | 3      | West      |
/// | 4      | Pickup    |
/// | 5      | Dropoff   |
///
/// ## Observation Space
///
/// There are 500 discrete states encoded as:
/// `((taxi_row * 5 + taxi_col) * 5 + passenger_location) * 4 + destination`
///
/// Passenger locations: 0=Red, 1=Green, 2=Yellow, 3=Blue, 4=In taxi
///
/// Destinations: 0=Red, 1=Green, 2=Yellow, 3=Blue
///
/// ## Starting State
///
/// The initial state is sampled uniformly from states where the passenger
/// is neither at their destination nor inside the taxi.
///
/// ## Rewards
///
/// - **-1** per step (time penalty)
/// - **+20** successful dropoff at destination
/// - **-10** illegal pickup or dropoff
///
/// ## Episode End
///
/// The episode ends when the taxi successfully drops off the passenger at the destination.
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"`, `"ansi"`, or `"rgb_array"`).
/// - `isRainy`: If `true`, movement has 80% intended direction, 10% slip left/right.
/// - `ficklePassenger`: If `true`, 30% chance passenger changes destination after first pickup.
///
/// ## Version History
///
/// - v1: initial
public final class Taxi: Env {
    private static let map: [String] = [
        "+---------+",
        "|R: | : :G|",
        "| : | : : |",
        "| : : : : |",
        "| | : | : |",
        "|Y| : |B: |",
        "+---------+",
    ]

    /// The grid positions of the four colored stops.
    public static let locs: [(row: Int, col: Int)] = [(0, 0), (0, 4), (4, 0), (4, 3)]
    /// The letters of the four colored stops: R, G, Y and B.
    public static let locColors: [String] = ["R", "G", "Y", "B"]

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

    private let desc: [[UInt8]]
    private let maxRow: Int = 4
    private let maxCol: Int = 4
    private let numStates: Int = 500
    private let numActions: Int = 6

    private let isRainy: Bool
    private let ficklePassenger: Bool
    /// Probability that a rainy move goes in the intended direction (Gymnasium's `rainy_probability`).
    public let rainyProbability: Double
    /// Probability that a fickle passenger changes destination in an episode (`fickle_probability`).
    public let fickleProbability: Double

    private typealias Transition = (prob: Double, nextState: Int, reward: Double, terminated: Bool)
    private var P: [[Int: [Transition]]]
    private var initialStateDistrib: [Double]

    private var s: Int = 0
    private var lastAction: Int?
    private var taxiOrientation: Int = 0
    private var fickleStep: Bool = false

    private var generator: SeededGenerator?

    #if canImport(SwiftUI)
        private var lastRGBFrame: CGImage?
    #endif

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - isRainy: Whether moves can slip perpendicular to the chosen direction.
    ///   - ficklePassenger: Whether the passenger may change destination after pickup.
    ///   - rainyProbability: The probability of moving in the chosen direction when rainy.
    ///   - fickleProbability: The probability that a fickle passenger changes destination.
    public init(
        renderMode: RenderMode? = nil,
        isRainy: Bool = false,
        ficklePassenger: Bool = false,
        rainyProbability: Double = 0.8,
        fickleProbability: Double = 0.3
    ) {
        self.renderMode = renderMode
        self.isRainy = isRainy
        self.ficklePassenger = ficklePassenger
        self.rainyProbability = rainyProbability
        self.fickleProbability = fickleProbability

        self.desc = Self.map.map { Array($0.utf8) }

        self.actionSpace = Discrete(n: numActions)
        self.observationSpace = Discrete(n: numStates)

        self.P = Array(repeating: [:], count: numStates)
        self.initialStateDistrib = Array(repeating: 0.0, count: numStates)

        for row in 0..<5 {
            for col in 0..<5 {
                for passIdx in 0..<5 {
                    for destIdx in 0..<4 {
                        let state = Self.encode(
                            taxiRow: row, taxiCol: col, passLoc: passIdx, destIdx: destIdx)

                        if passIdx < 4 && passIdx != destIdx {
                            initialStateDistrib[state] = 1.0
                        }

                        P[state] = [:]
                        for action in 0..<numActions {
                            if isRainy {
                                P[state][action] = buildRainyTransitions(
                                    row: row, col: col, passIdx: passIdx, destIdx: destIdx,
                                    action: action
                                )
                            } else {
                                P[state][action] = buildDryTransitions(
                                    row: row, col: col, passIdx: passIdx, destIdx: destIdx,
                                    action: action
                                )
                            }
                        }
                    }
                }
            }
        }

        let total = initialStateDistrib.reduce(0, +)
        if total > 0 {
            initialStateDistrib = initialStateDistrib.map { $0 / total }
        }
    }

    /// Returns the state index of a taxi position, passenger location and destination.
    public static func encode(taxiRow: Int, taxiCol: Int, passLoc: Int, destIdx: Int) -> Int {
        var i = taxiRow
        i *= 5
        i += taxiCol
        i *= 5
        i += passLoc
        i *= 4
        i += destIdx
        return i
    }

    /// Returns the taxi position, passenger location and destination of a state index.
    public static func decode(_ state: Int) -> (
        taxiRow: Int, taxiCol: Int, passLoc: Int, destIdx: Int
    ) {
        var i = state
        let destIdx = i % 4
        i = i / 4
        let passLoc = i % 5
        i = i / 5
        let taxiCol = i % 5
        i = i / 5
        let taxiRow = i
        return (taxiRow, taxiCol, passLoc, destIdx)
    }

    private func pickup(taxiLoc: (Int, Int), passIdx: Int, reward: Double) -> (
        newPassIdx: Int, newReward: Double
    ) {
        if passIdx < 4 && taxiLoc == Self.locs[passIdx] {
            return (4, reward)
        } else {
            return (passIdx, -10.0)
        }
    }

    private func dropoff(taxiLoc: (Int, Int), passIdx: Int, destIdx: Int, defaultReward: Double)
        -> (newPassIdx: Int, newReward: Double, terminated: Bool)
    {
        if taxiLoc == Self.locs[destIdx] && passIdx == 4 {
            return (destIdx, 20.0, true)
        } else if Self.locs.contains(where: { $0 == taxiLoc }) && passIdx == 4 {
            let newPassIdx = Self.locs.firstIndex(where: { $0 == taxiLoc })!
            return (newPassIdx, defaultReward, false)
        } else {
            return (passIdx, -10.0, false)
        }
    }

    private func canMoveEast(row: Int, col: Int) -> Bool {
        let charIndex = 2 * col + 2
        return desc[1 + row][charIndex] == UInt8(ascii: ":")
    }

    private func canMoveWest(row: Int, col: Int) -> Bool {
        let charIndex = 2 * col
        return desc[1 + row][charIndex] == UInt8(ascii: ":")
    }

    private func buildDryTransitions(row: Int, col: Int, passIdx: Int, destIdx: Int, action: Int)
        -> [Transition]
    {
        let taxiLoc = (row, col)
        var newRow = row
        var newCol = col
        var newPassIdx = passIdx
        var reward: Double = -1.0
        var terminated = false

        switch action {
        case 0:
            newRow = min(row + 1, maxRow)
        case 1:
            newRow = max(row - 1, 0)
        case 2:
            if canMoveEast(row: row, col: col) {
                newCol = min(col + 1, maxCol)
            }
        case 3:
            if canMoveWest(row: row, col: col) {
                newCol = max(col - 1, 0)
            }
        case 4:
            let result = pickup(taxiLoc: taxiLoc, passIdx: newPassIdx, reward: reward)
            newPassIdx = result.newPassIdx
            reward = result.newReward
        case 5:
            let result = dropoff(
                taxiLoc: taxiLoc, passIdx: newPassIdx, destIdx: destIdx, defaultReward: reward)
            newPassIdx = result.newPassIdx
            reward = result.newReward
            terminated = result.terminated
        default:
            break
        }

        let newState = Self.encode(
            taxiRow: newRow, taxiCol: newCol, passLoc: newPassIdx, destIdx: destIdx)
        return [(1.0, newState, reward, terminated)]
    }

    private func calcNewPosition(row: Int, col: Int, movement: (Int, Int), checkEast: Bool) -> (
        Int, Int
    ) {
        let (dr, dc) = movement
        let newRow = max(0, min(row + dr, maxRow))
        let newCol = max(0, min(col + dc, maxCol))

        if dc > 0 {
            if canMoveEast(row: row, col: col) {
                return (newRow, newCol)
            }
        } else if dc < 0 {
            if canMoveWest(row: row, col: col) {
                return (newRow, newCol)
            }
        } else {
            return (newRow, newCol)
        }

        return (row, col)
    }

    private func buildRainyTransitions(row: Int, col: Int, passIdx: Int, destIdx: Int, action: Int)
        -> [Transition]
    {
        let taxiLoc = (row, col)
        var newRow = row
        var newCol = col
        var newPassIdx = passIdx
        var reward: Double = -1.0
        var terminated = false

        let moves: [Int: ((Int, Int), (Int, Int), (Int, Int))] = [
            0: ((1, 0), (0, -1), (0, 1)),
            1: ((-1, 0), (0, -1), (0, 1)),
            2: ((0, 1), (1, 0), (-1, 0)),
            3: ((0, -1), (1, 0), (-1, 0)),
        ]

        if action <= 3 {
            let canMove: Bool
            switch action {
            case 0:
                canMove = row < maxRow
            case 1:
                canMove = row > 0
            case 2:
                canMove = col < maxCol && canMoveEast(row: row, col: col)
            case 3:
                canMove = col > 0 && canMoveWest(row: row, col: col)
            default:
                canMove = false
            }

            if canMove, let (intended, left, right) = moves[action] {
                let (dr, dc) = intended
                newRow = max(0, min(row + dr, maxRow))
                newCol = max(0, min(col + dc, maxCol))

                let leftPos = calcNewPosition(
                    row: row, col: col, movement: left, checkEast: left.1 > 0)
                let rightPos = calcNewPosition(
                    row: row, col: col, movement: right, checkEast: right.1 > 0)

                let intendedState = Self.encode(
                    taxiRow: newRow, taxiCol: newCol, passLoc: newPassIdx, destIdx: destIdx)
                let leftState = Self.encode(
                    taxiRow: leftPos.0, taxiCol: leftPos.1, passLoc: newPassIdx, destIdx: destIdx)
                let rightState = Self.encode(
                    taxiRow: rightPos.0, taxiCol: rightPos.1, passLoc: newPassIdx, destIdx: destIdx)

                let lateral = (1 - rainyProbability) / 2
                return [
                    (rainyProbability, intendedState, -1.0, false),
                    (lateral, leftState, -1.0, false),
                    (lateral, rightState, -1.0, false),
                ]
            } else {
                let state = Self.encode(
                    taxiRow: row, taxiCol: col, passLoc: newPassIdx, destIdx: destIdx)
                return [(1.0, state, -1.0, false)]
            }
        } else if action == 4 {
            let result = pickup(taxiLoc: taxiLoc, passIdx: newPassIdx, reward: reward)
            newPassIdx = result.newPassIdx
            reward = result.newReward
        } else if action == 5 {
            let result = dropoff(
                taxiLoc: taxiLoc, passIdx: newPassIdx, destIdx: destIdx, defaultReward: reward)
            newPassIdx = result.newPassIdx
            reward = result.newReward
            terminated = result.terminated
        }

        let newState = Self.encode(
            taxiRow: newRow, taxiCol: newCol, passLoc: newPassIdx, destIdx: destIdx)
        return [(1.0, newState, reward, terminated)]
    }

    /// Returns 1 for each action that changes `state` and 0 for the others.
    public func actionMask(for state: Int) -> [Int] {
        var mask = [Int](repeating: 0, count: 6)
        let (taxiRow, taxiCol, passLoc, destIdx) = Self.decode(state)

        if taxiRow < 4 { mask[0] = 1 }
        if taxiRow > 0 { mask[1] = 1 }
        if taxiCol < 4 && canMoveEast(row: taxiRow, col: taxiCol) { mask[2] = 1 }
        if taxiCol > 0 && canMoveWest(row: taxiRow, col: taxiCol) { mask[3] = 1 }

        if passLoc < 4 && (taxiRow, taxiCol) == Self.locs[passLoc] {
            mask[4] = 1
        }

        if passLoc == 4 {
            let taxiLoc = (taxiRow, taxiCol)
            if taxiLoc == Self.locs[destIdx] || Self.locs.contains(where: { $0 == taxiLoc }) {
                mask[5] = 1
            }
        }

        return mask
    }

    private func actionMaskInfo(for state: Int) -> InfoValue {
        .array(actionMask(for: state).map { .int($0) })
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
        guard var generator else {
            throw GymnazoError.invalidState("Missing random generator")
        }
        guard let sampledState = generator.weightedIndex(initialStateDistrib) else {
            throw GymnazoError.invalidState("Initial-state probabilities are invalid")
        }
        s = sampledState

        lastAction = nil
        taxiOrientation = 0

        if ficklePassenger {
            fickleStep = generator.uniform(in: 0...1) < Float(fickleProbability)
        } else {
            fickleStep = false
        }
        self.generator = generator

        return Reset(
            obs: toMLX(s),
            info: [
                "prob": 1.0,
                "action_mask": actionMaskInfo(for: s),
            ]
        )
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

        let (p, newState, reward, terminated) = transitions[i]

        let (shadowRow, shadowCol, shadowPassLoc, shadowDestIdx) = Self.decode(s)
        var (taxiRow, taxiCol, passLoc, destIdx) = Self.decode(newState)

        if ficklePassenger && fickleStep && shadowPassLoc == 4
            && (taxiRow != shadowRow || taxiCol != shadowCol)
        {
            fickleStep = false

            var possibleDestinations = [Int]()
            for i in 0..<Self.locs.count {
                if i != shadowDestIdx {
                    possibleDestinations.append(i)
                }
            }

            destIdx =
                possibleDestinations[
                    Int.random(in: possibleDestinations.indices, using: &generator)
                ]

            s = Self.encode(taxiRow: taxiRow, taxiCol: taxiCol, passLoc: passLoc, destIdx: destIdx)
        } else {
            s = newState
        }
        self.generator = generator

        lastAction = a
        if a <= 3 {
            taxiOrientation = a
        }

        return Step(
            obs: toMLX(s),
            reward: reward,
            terminated: terminated,
            truncated: false,
            info: [
                "prob": .double(p),
                "action_mask": actionMaskInfo(for: s),
            ]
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
        var out = desc.map { $0.map { Character(UnicodeScalar($0)) } }
        let (taxiRow, taxiCol, passIdx, destIdx) = Self.decode(s)

        let taxiCharIndex = 2 * taxiCol + 1
        let taxiRowIndex = 1 + taxiRow

        if passIdx < 4 {
            out[taxiRowIndex][taxiCharIndex] = "T"
            let (pi, pj) = Self.locs[passIdx]
            out[1 + pi][2 * pj + 1] = "P"
        } else {
            out[taxiRowIndex][taxiCharIndex] = "@"
        }

        let (di, dj) = Self.locs[destIdx]
        if out[1 + di][2 * dj + 1] != "T" && out[1 + di][2 * dj + 1] != "@"
            && out[1 + di][2 * dj + 1] != "P"
        {
            out[1 + di][2 * dj + 1] = "D"
        }

        var result = out.map { String($0) }.joined(separator: "\n")

        if let action = lastAction {
            let actionNames = ["South", "North", "East", "West", "Pickup", "Dropoff"]
            result += "\n (\(actionNames[action]))"
        }

        result += "\nLegend: T=Taxi, @=Taxi+Passenger, P=Passenger, D=Destination"

        return result
    }

    #if canImport(SwiftUI)
        /// The most recently rendered image.
        public var latestRGBFrame: CGImage? {
            lastRGBFrame
        }

        /// Renders the current state as an image, or `nil` if drawing fails.
        public func renderRGBArray() -> CGImage? {
            let image = ToyTextImageRenderer.image(taxi: currentSnapshot)
            lastRGBFrame = image
            return image
        }

        /// The state needed to draw the current frame.
        public var currentSnapshot: TaxiRenderSnapshot {
            let (taxiRow, taxiCol, passIdx, destIdx) = Self.decode(s)
            return TaxiRenderSnapshot(
                taxiRow: taxiRow,
                taxiCol: taxiCol,
                passIdx: passIdx,
                destIdx: destIdx,
                taxiOrientation: taxiOrientation,
                lastAction: lastAction
            )
        }

        /// Returns a SwiftUI view of the current state.
        @MainActor
        public func humanView() -> TaxiCanvasView {
            TaxiCanvasView(snapshot: currentSnapshot)
        }
    #endif
}

#if canImport(SwiftUI)
    /// Taxi SwiftUI Snapshot
    public struct TaxiRenderSnapshot: Sendable, Equatable {
        /// The taxi's row.
        public let taxiRow: Int
        /// The taxi's column.
        public let taxiCol: Int
        /// The passenger location: a stop index, or 4 when in the taxi.
        public let passIdx: Int
        /// The destination stop index.
        public let destIdx: Int
        /// The direction the taxi faces.
        public let taxiOrientation: Int
        /// The last action, or `nil` before the first step.
        public let lastAction: Int?
    }

    /// SwiftUI Canvas view
    public struct TaxiCanvasView: View {
        /// The state to draw.
        public let snapshot: TaxiRenderSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: TaxiRenderSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                context.withCGContext { cgContext in
                    ToyTextImageRenderer.draw(
                        taxi: snapshot,
                        on: FrameCanvas(context: cgContext, size: size, origin: .topLeft)
                    )
                }
            }
            .frame(
                width: ToyTextImageRenderer.taxiSize.width,
                height: ToyTextImageRenderer.taxiSize.height
            )
        }
    }
#endif
