import CoreGraphics
import MLX
import Testing

@testable import Gymnazo

@Suite("Poster views")
struct PosterTests {
    static func pixels(
        _ size: CGSize, _ draw: (FrameCanvas) -> Void
    ) throws -> [UInt8] {
        // A color no poster uses, so an area that wasn't painted shows up.
        let unpainted = FrameColor(255, 0, 255)
        let image = FrameCanvas.image(
            width: Int(size.width), height: Int(size.height), origin: .topLeft,
            background: unpainted, draw: draw)
        return try #require(image?.toMLXArray()).asArray(UInt8.self)
    }

    static func isPainted(_ pixels: [UInt8]) -> Bool {
        !stride(from: 0, to: pixels.count, by: 3).contains {
            pixels[$0] == 255 && pixels[$0 + 1] == 0 && pixels[$0 + 2] == 255
        }
    }

    static func snapshot<S: Sendable>(_ id: String, _ type: S.Type) async throws -> S {
        var env = try await Gymnazo.make(id, options: ["render_mode": "human"])
        _ = try env.reset(seed: 3)
        guard case .other(let value)? = try env.render() else {
            throw GymnazoError.invalidState("\(id) returned no snapshot")
        }
        return try #require(value as? S)
    }

    @Test
    @MainActor
    func everyPosterFillsItsCanvas() async throws {
        let cartPole = try await Self.snapshot("CartPole", CartPoleSnapshot.self)
        let mountainCar = try await Self.snapshot("MountainCar", MountainCarSnapshot.self)
        let acrobot = try await Self.snapshot("Acrobot", AcrobotSnapshot.self)
        let pendulum = try await Self.snapshot("Pendulum", PendulumSnapshot.self)
        let drone = try await Self.snapshot("Drone", DroneSnapshot.self)
        let lander = try await Self.snapshot("LunarLander", LunarLanderSnapshot.self)
        let snake = try await Self.snapshot("Snake", SnakeSnapshot.self)
        let mines = try await Self.snapshot("Minesweeper", MinesweeperSnapshot.self)
        let bird = try await Self.snapshot("FlappyBird", FlappyBirdSnapshot.self)
        let bricks = try await Self.snapshot("BrickBreaker", BrickBreakerSnapshot.self)
        let tiles = try await Self.snapshot("2048", TwentyFortyEightSnapshot.self)
        let blocks = try await Self.snapshot("FallingBlocks", FallingBlocksSnapshot.self)
        let lake = try await Self.snapshot("FrozenLake8x8", FrozenLakeRenderSnapshot.self)
        let cards = try await Self.snapshot("Blackjack", BlackjackRenderSnapshot.self)
        let cliff = try await Self.snapshot("CliffWalking", CliffWalkingRenderSnapshot.self)
        let taxi = try await Self.snapshot("Taxi", TaxiRenderSnapshot.self)
        let door = try await Self.snapshot("KeyDoor", KeyDoorSnapshot.self)

        let posters: [(String, CGSize, (FrameCanvas) -> Void)] = [
            ("CartPole", Poster.wide, { Poster.draw(cartPole: cartPole, on: $0) }),
            ("MountainCar", Poster.wide, { Poster.draw(mountainCar: mountainCar, on: $0) }),
            ("Acrobot", Poster.acrobotSize, { Poster.draw(acrobot: acrobot, on: $0) }),
            ("Pendulum", Poster.square, { Poster.draw(pendulum: pendulum, on: $0) }),
            ("empty Pendulum", Poster.square, { Poster.draw(pendulum: nil, on: $0) }),
            ("Drone", Poster.droneSize, { Poster.draw(drone: drone, on: $0) }),
            ("LunarLander", Poster.wide, { Poster.draw(lunarLander: lander, on: $0) }),
            ("Snake", Poster.square, { Poster.draw(snake: snake, on: $0) }),
            (
                "Minesweeper", Poster.minesweeperSize(for: mines),
                { Poster.draw(minesweeper: mines, on: $0) }
            ),
            ("FlappyBird", Poster.wide, { Poster.draw(flappyBird: bird, on: $0) }),
            ("BrickBreaker", Poster.wide, { Poster.draw(brickBreaker: bricks, on: $0) }),
            ("2048", Poster.square, { Poster.draw(twentyFortyEight: tiles, on: $0) }),
            ("FallingBlocks", Poster.square, { Poster.draw(fallingBlocks: blocks, on: $0) }),
            (
                "FrozenLake", Poster.frozenLakeSize(rows: lake.rows, cols: lake.cols),
                { Poster.draw(frozenLake: lake, on: $0) }
            ),
            (
                "Blackjack", ToyTextImageRenderer.blackjackSize,
                { Poster.draw(blackjack: cards, on: $0) }
            ),
            (
                "CliffWalking", ToyTextImageRenderer.cliffWalkingSize,
                { Poster.draw(cliffWalking: cliff, on: $0) }
            ),
            ("Taxi", ToyTextImageRenderer.taxiSize, { Poster.draw(taxi: taxi, on: $0) }),
            (
                "KeyDoor", KeyDoorRenderer.frameSize(for: door),
                { Poster.draw(keyDoor: door, on: $0) }
            ),
        ]
        for (name, size, draw) in posters {
            #expect(
                Self.isPainted(try Self.pixels(size, draw)), "\(name) left part of its canvas empty"
            )
        }
    }

    @Test
    func taxiShowsAPassengerOnBoard() throws {
        func draw(passenger: Int, destination: Int) throws -> [UInt8] {
            let snapshot = TaxiRenderSnapshot(
                taxiRow: 2, taxiCol: 2, passIdx: passenger, destIdx: destination,
                taxiOrientation: 0, lastAction: nil)
            return try Self.pixels(ToyTextImageRenderer.taxiSize) {
                Poster.draw(taxi: snapshot, on: $0)
            }
        }
        let waiting = try draw(passenger: 0, destination: 1)
        #expect(try draw(passenger: 4, destination: 1) != waiting)
        #expect(try draw(passenger: 0, destination: 2) != waiting)
    }

    @Test
    func blackjackFitsALongHand() throws {
        // The longest hand that doesn't bust, plus the card that busts it.
        let snapshot = BlackjackRenderSnapshot(
            playerSum: 22, dealerCard: 10, usableAce: false, dealerCardSuit: "S",
            dealerCardValueStr: "K", playerCardValueStrs: Array(repeating: "A", count: 22),
            playerCardSuits: Array(repeating: "H", count: 22))
        let size = ToyTextImageRenderer.blackjackSize
        let pixels = try Self.pixels(size) { Poster.draw(blackjack: snapshot, on: $0) }
        let row = 370 * Int(size.width) * 3
        for column in [0, Int(size.width) - 1] {
            #expect(pixels[row + column * 3] != 255, "A card reaches the edge of the table")
        }
    }
}
