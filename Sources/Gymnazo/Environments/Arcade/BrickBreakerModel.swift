import Foundation

/// Brick Breaker rules on a unit square, with `y` growing downward from the top edge.
struct BrickBreakerModel: Sendable {
    static let brickRows = 5
    static let brickColumns = 8
    static let brickTop = 0.1
    static let brickHeight = 0.05
    static let paddleWidth = 0.2
    static let paddleSpeed = 0.04
    static let paddleY = 0.95
    static let ballSpeed = 0.03
    static let ballRadius = 0.015
    static let serveY = 0.6
    static let maxBounceAngle = Double.pi / 3
    static let actionCount = 3
    static let observationCount = 5 + brickRows * brickColumns

    private(set) var ballX = 0.5
    private(set) var ballY = serveY
    private(set) var velocityX = 0.0
    private(set) var velocityY = 0.0
    private(set) var paddleX = 0.5
    private(set) var bricks = [Bool](repeating: true, count: brickRows * brickColumns)
    private(set) var score = 0

    private var generator: SeededGenerator?
    private var needsReset = true

    static var observationLow: [Float] {
        [0, 0, -1, -1, 0] + [Float](repeating: 0, count: brickRows * brickColumns)
    }

    mutating func reset(seed: UInt64?) -> [Float] {
        var generator =
            seed.map(SeededGenerator.init(seed:)) ?? self.generator
            ?? SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        let angle = Double(generator.uniform(in: -Float.pi / 4...Float.pi / 4))
        ballX = Double(generator.uniform(in: 0.3...0.7))
        self.generator = generator

        ballY = Self.serveY
        velocityX = Self.ballSpeed * sin(angle)
        velocityY = Self.ballSpeed * cos(angle)
        paddleX = 0.5
        bricks = [Bool](repeating: true, count: Self.brickRows * Self.brickColumns)
        score = 0
        needsReset = false
        return observation
    }

    /// Moves the paddle, then the ball: first sideways, then vertically.
    mutating func step(action: Int) throws -> Result {
        guard (0..<Self.actionCount).contains(action) else {
            throw GymnazoError.invalidAction("BrickBreaker actions must be 0, 1, or 2.")
        }
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }

        let halfPaddle = Self.paddleWidth / 2
        paddleX = min(
            max(paddleX + Double(action - 1) * Self.paddleSpeed, halfPaddle), 1 - halfPaddle)

        let broken = moveSideways() + moveVertically()
        score += broken

        let lost = ballY > 1
        let won = score == bricks.count
        needsReset = lost || won
        return Result(
            observation: observation,
            reward: Double(broken) - (lost ? 1 : 0),
            terminated: needsReset,
            score: score,
            won: won
        )
    }

    var snapshot: BrickBreakerSnapshot {
        BrickBreakerSnapshot(
            brickRows: Self.brickRows,
            brickColumns: Self.brickColumns,
            bricks: bricks,
            ballX: ballX,
            ballY: ballY,
            paddleX: paddleX,
            score: score
        )
    }

    /// Places the ball and paddle for tests.
    mutating func place(
        ballX: Double,
        ballY: Double,
        velocityX: Double,
        velocityY: Double,
        paddleX: Double
    ) {
        self.ballX = ballX
        self.ballY = ballY
        self.velocityX = velocityX
        self.velocityY = velocityY
        self.paddleX = paddleX
    }

    private mutating func moveSideways() -> Int {
        var next = ballX + velocityX
        if next < Self.ballRadius || next > 1 - Self.ballRadius {
            velocityX = -velocityX
            next = min(max(next, Self.ballRadius), 1 - Self.ballRadius)
        }
        if let brick = brickIndex(x: next, y: ballY) {
            bricks[brick] = false
            velocityX = -velocityX
            return 1
        }
        ballX = next
        return 0
    }

    private mutating func moveVertically() -> Int {
        var next = ballY + velocityY
        if next < Self.ballRadius {
            velocityY = -velocityY
            next = Self.ballRadius
        }
        if let brick = brickIndex(x: ballX, y: next) {
            bricks[brick] = false
            velocityY = -velocityY
            return 1
        }

        let halfPaddle = Self.paddleWidth / 2
        let crossesPaddle = velocityY > 0 && ballY <= Self.paddleY && next >= Self.paddleY
        if crossesPaddle, abs(ballX - paddleX) <= halfPaddle + Self.ballRadius {
            let offset = min(max((ballX - paddleX) / halfPaddle, -1), 1)
            let angle = offset * Self.maxBounceAngle
            velocityX = Self.ballSpeed * sin(angle)
            velocityY = -Self.ballSpeed * cos(angle)
            next = Self.paddleY
        }
        ballY = next
        return 0
    }

    /// The index of the unbroken brick at a point, if there is one.
    private func brickIndex(x: Double, y: Double) -> Int? {
        let row = Int(((y - Self.brickTop) / Self.brickHeight).rounded(.down))
        guard (0..<Self.brickRows).contains(row) else { return nil }
        let column = min(max(Int(x * Double(Self.brickColumns)), 0), Self.brickColumns - 1)
        let index = row * Self.brickColumns + column
        return bricks[index] ? index : nil
    }

    private var observation: [Float] {
        [
            Float(ballX),
            Float(min(ballY, 1)),
            Float(velocityX / Self.ballSpeed),
            Float(velocityY / Self.ballSpeed),
            Float(paddleX),
        ] + bricks.map { $0 ? 1 : 0 }
    }

    struct Result: Sendable {
        let observation: [Float]
        let reward: Double
        let terminated: Bool
        let score: Int
        let won: Bool
    }
}
