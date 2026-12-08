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

/// Blackjack is a card game where the goal is to beat the dealer by obtaining cards
/// that sum to closer to 21 (without going over 21) than the dealer's cards.
///
/// ## Description
///
/// The game starts with the dealer having one face up and one face down card,
/// while the player has two face up cards. All cards are drawn from an infinite deck
/// (i.e., with replacement).
///
/// The card values are:
/// - Face cards (Jack, Queen, King) have a point value of 10.
/// - Aces can either count as 11 (called a 'usable ace') or 1.
/// - Numerical cards (2-10) have a value equal to their number.
///
/// The player can request additional cards (hit) until they decide to stop (stick)
/// or exceed 21 (bust, immediate loss).
///
/// After the player sticks, the dealer reveals their facedown card and draws cards
/// until their sum is 17 or greater. If the dealer goes bust, the player wins.
///
/// If neither the player nor the dealer busts, the outcome (win, lose, draw) is
/// decided by whose sum is closer to 21.
///
/// ## Action Space
///
/// The action is an `Int` in the range `{0, 1}`:
///
/// | Action | Meaning |
/// |--------|---------|
/// | 0      | Stick   |
/// | 1      | Hit     |
///
/// ## Observation Space
///
/// The observation is a `Tuple(Discrete(32), Discrete(11), Discrete(2))`:
/// - Player's current sum (0-31).
/// - Dealer's showing card (0-10, where 1 is ace).
/// - Whether the player holds a usable ace (0 or 1).
///
/// ## Starting State
///
/// Both player and dealer are dealt two cards from an infinite deck.
///
/// ## Rewards
///
/// - Win game: **+1**
/// - Lose game: **-1**
/// - Draw game: **0**
/// - Win with natural blackjack: **+1.5** (if `natural` is `true`) or **+1**
///
/// ## Episode End
///
/// The episode ends if:
///
/// **Termination:**
/// 1. The player hits and the sum of hand exceeds 21.
/// 2. The player sticks.
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"` or `"rgb_array"`).
/// - `natural`: Whether to give an additional reward (+1.5) for starting with a natural blackjack.
/// - `sab`: Whether to follow the exact rules from Sutton and Barto. If `true`, `natural` is ignored.
///
/// ## Version History
///
/// - v1: initial implementation
public final class Blackjack: Env {
    private static let deck: [Int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]

    /// Rendering metadata, keyed like Gymnasium's `metadata` dictionary.
    public static var metadata: [String: Any] {
        [
            "render_modes": ["human", "rgb_array"],
            "render_fps": 4,
        ]
    }

    public let actionSpace: any Space
    public let observationSpace: any Space
    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private let natural: Bool
    private let sab: Bool

    private var player: [Int] = []
    private var dealer: [Int] = []

    private var dealerTopCardSuit: String = "S"
    private var dealerTopCardValueStr: String = "A"

    private var playerCardSuits: [String] = []
    private var playerCardValueStrs: [String] = []

    private var generator: SeededGenerator?
    private var renderGenerator: SeededGenerator?

    #if canImport(SwiftUI)
        private var lastRGBFrame: CGImage?
    #endif

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - natural: Whether a natural blackjack pays 1.5.
    ///   - sab: Whether to follow the Sutton and Barto rules, which override `natural`.
    public init(
        renderMode: RenderMode? = nil,
        natural: Bool = false,
        sab: Bool = false
    ) {
        self.renderMode = renderMode
        self.natural = natural
        self.sab = sab

        self.actionSpace = Discrete(n: 2)
        self.observationSpace = Tuple(Discrete(n: 32), Discrete(n: 11), Discrete(n: 2))
    }

    private static func drawCard(using generator: inout SeededGenerator) -> Int {
        deck[Int.random(in: deck.indices, using: &generator)]
    }

    private static func drawHand(using generator: inout SeededGenerator) -> [Int] {
        [drawCard(using: &generator), drawCard(using: &generator)]
    }

    private static func usableAce(_ hand: [Int]) -> Bool {
        hand.contains(1) && hand.reduce(0, +) + 10 <= 21
    }

    private static func sumHand(_ hand: [Int]) -> Int {
        if usableAce(hand) {
            return hand.reduce(0, +) + 10
        }
        return hand.reduce(0, +)
    }

    private static func isBust(_ hand: [Int]) -> Bool {
        sumHand(hand) > 21
    }

    private static func score(_ hand: [Int]) -> Int {
        isBust(hand) ? 0 : sumHand(hand)
    }

    private static func isNatural(_ hand: [Int]) -> Bool {
        hand.sorted() == [1, 10]
    }

    private static func compare(_ a: Int, _ b: Int) -> Double {
        if a > b { return 1.0 }
        if a < b { return -1.0 }
        return 0.0
    }

    private static let suits = ["C", "D", "H", "S"]
    private static let faceCards = ["J", "Q", "K"]

    private func generateCardDisplay(
        value: Int,
        using generator: inout SeededGenerator
    ) -> (valueStr: String, suit: String) {
        let suit = Self.suits[Int.random(in: Self.suits.indices, using: &generator)]

        let valueStr: String
        if value == 1 {
            valueStr = "A"
        } else if value == 10 {
            let face = Self.faceCards[Int.random(in: Self.faceCards.indices, using: &generator)]
            return (face, suit)
        } else {
            valueStr = String(value)
        }

        return (valueStr, suit)
    }

    private func getObs() -> MLXArray {
        let playerSum = Self.sumHand(player)
        let usableAce = Self.usableAce(player) ? 1 : 0
        return MLXArray([Int32(playerSum), Int32(dealer[0]), Int32(usableAce)])
    }

    public func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        if let seed {
            generator = SeededGenerator(seed: seed)
            renderGenerator = SeededGenerator(seed: seed ^ 0x9E37_79B9_7F4A_7C15)
        } else {
            if generator == nil {
                generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
            }
            if renderGenerator == nil {
                renderGenerator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
            }
        }

        guard var generator else {
            throw GymnazoError.invalidState("Failed to initialize random generator")
        }
        guard var renderGenerator else {
            throw GymnazoError.invalidState("Failed to initialize render random generator")
        }

        let dealerHand = Self.drawHand(using: &generator)
        var playerHand = Self.drawHand(using: &generator)

        while Self.sumHand(playerHand) < 12 {
            playerHand.append(Self.drawCard(using: &generator))
        }
        self.generator = generator

        dealer = dealerHand
        player = playerHand

        let obs = getObs()

        let (dealerValStr, dealerSuit) = generateCardDisplay(
            value: dealer[0], using: &renderGenerator)
        dealerTopCardValueStr = dealerValStr
        dealerTopCardSuit = dealerSuit

        playerCardSuits = []
        playerCardValueStrs = []
        for cardValue in player {
            let (valStr, suit) = generateCardDisplay(
                value: cardValue,
                using: &renderGenerator
            )
            playerCardValueStrs.append(valStr)
            playerCardSuits.append(suit)
        }
        self.renderGenerator = renderGenerator

        return Reset(obs: obs, info: [:])
    }

    public func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        guard actionSpace.contains(action) else {
            throw GymnazoError.invalidAction("Invalid action: \(a)")
        }
        guard var generator else {
            throw GymnazoError.stepBeforeReset
        }

        var terminated = false
        var reward: Double = 0.0

        if a == 1 {
            let newCard = Self.drawCard(using: &generator)
            player.append(newCard)

            if renderGenerator == nil {
                renderGenerator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
            }
            guard var renderGenerator else {
                throw GymnazoError.invalidState("Missing render random generator")
            }
            let (valStr, suit) = generateCardDisplay(
                value: newCard,
                using: &renderGenerator
            )
            self.renderGenerator = renderGenerator
            playerCardValueStrs.append(valStr)
            playerCardSuits.append(suit)

            if Self.isBust(player) {
                terminated = true
                reward = -1.0
            }
        } else {
            terminated = true

            while Self.sumHand(dealer) < 17 {
                dealer.append(Self.drawCard(using: &generator))
            }

            reward = Self.compare(Self.score(player), Self.score(dealer))

            if sab && Self.isNatural(player) && !Self.isNatural(dealer) {
                reward = 1.0
            } else if !sab && natural && Self.isNatural(player) && reward == 1.0 {
                reward = 1.5
            }
        }

        self.generator = generator
        return Step(
            obs: getObs(),
            reward: reward,
            terminated: terminated,
            truncated: false,
            info: [:]
        )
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
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            print("[Gymnazo] Unsupported renderMode \(mode.rawValue).")
            return nil
        }
    }

    #if canImport(SwiftUI)
        /// The most recently rendered image.
        public var latestRGBFrame: CGImage? {
            lastRGBFrame
        }

        /// Renders the current state as an image, or `nil` if drawing fails.
        public func renderRGBArray() -> CGImage? {
            let image = ToyTextImageRenderer.image(blackjack: currentSnapshot)
            lastRGBFrame = image
            return image
        }

        /// The state needed to draw the current frame.
        public var currentSnapshot: BlackjackRenderSnapshot {
            BlackjackRenderSnapshot(
                playerSum: Self.sumHand(player),
                dealerCard: dealer.first ?? 0,
                usableAce: Self.usableAce(player),
                dealerCardSuit: dealerTopCardSuit,
                dealerCardValueStr: dealerTopCardValueStr,
                playerCardValueStrs: playerCardValueStrs,
                playerCardSuits: playerCardSuits
            )
        }

        /// Returns a SwiftUI view of the current state.
        @MainActor
        public func humanView() -> BlackjackCanvasView {
            BlackjackCanvasView(snapshot: currentSnapshot)
        }
    #endif
}

#if canImport(SwiftUI)
    /// Snapshot of Blackjack game state used by SwiftUI renderers.
    public struct BlackjackRenderSnapshot: Sendable, Equatable {
        /// The sum of the player's cards.
        public let playerSum: Int
        /// The value of the dealer's showing card.
        public let dealerCard: Int
        /// Whether the player holds an ace counted as 11.
        public let usableAce: Bool
        /// The suit of the dealer's showing card.
        public let dealerCardSuit: String
        /// The rank of the dealer's showing card.
        public let dealerCardValueStr: String
        /// The ranks of the player's cards.
        public let playerCardValueStrs: [String]
        /// The suits of the player's cards.
        public let playerCardSuits: [String]
    }

    /// SwiftUI Canvas view that renders a snapshot of Blackjack.
    public struct BlackjackCanvasView: View {
        /// The state to draw.
        public let snapshot: BlackjackRenderSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: BlackjackRenderSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                context.withCGContext { cgContext in
                    ToyTextImageRenderer.draw(
                        blackjack: snapshot,
                        on: FrameCanvas(context: cgContext, size: size, origin: .topLeft)
                    )
                }
            }
            .frame(
                width: ToyTextImageRenderer.blackjackSize.width,
                height: ToyTextImageRenderer.blackjackSize.height
            )
        }
    }
#endif
